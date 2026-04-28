import numpy as np
from typing import Optional, Tuple
from dicom_parser import DICOMParser

try:
    import vtk
    from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from vtk.util import numpy_support
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False
    print("警告: VTK未安装，3D可视化功能将不可用")


class VolumeVisualizer:
    """DICOM数据3D可视化器"""

    def __init__(self):
        """初始化可视化器"""
        self.dicom_parser = None
        self.volume = None
        self.volume_mapper = None
        self.volume_property = None
        self.renderer = None
        self.render_window = None
        self.interactor = None

        self.isosurface_actor = None
        self.isosurface_mapper = None

        self.axial_image_actor = None
        self.sagittal_image_actor = None
        self.coronal_image_actor = None

        self.slice_positions = [0.5, 0.5, 0.5]  # 三个平面的位置（归一化）
        self.window_level = 2000
        self.window_center = 0
        self.isovalue = 100

    def set_dicom_data(self, dicom_parser: DICOMParser):
        """
        设置DICOM数据

        参数:
            dicom_parser: 已解析的DICOM解析器对象
        """
        self.dicom_parser = dicom_parser

    def _create_volume_data(self) -> Optional[vtk.vtkImageData]:
        """
        从DICOM数据创建VTK图像数据（优化版本）

        返回:
            VTK图像数据对象
        """
        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            return None

        try:
            # 获取numpy数组
            image_array = self.dicom_parser.image_array
            
            # VTK需要的维度顺序是 (x, y, z)，但DICOM通常是 (z, y, x)
            # 我们需要调整数组的顺序
            # 原始数组形状: (slices, rows, columns) = (z, y, x)
            # VTK期望: (x, y, z) = (columns, rows, slices)
            
            # 转置数组以匹配VTK的维度顺序
            # 从 (z, y, x) 转置为 (x, y, z)
            if image_array.ndim == 3:
                # 对于3D数组，转置维度
                # 原始: axis 0=z, 1=y, 2=x
                # 目标: axis 0=x, 1=y, 2=z
                image_array = np.transpose(image_array, (2, 1, 0))
            elif image_array.ndim == 2:
                # 对于2D数组，添加一个z维度
                # 原始: (y, x)
                # 目标: (x, y, 1)
                image_array = np.expand_dims(image_array, axis=0)  # (1, y, x)
                image_array = np.transpose(image_array, (2, 1, 0))  # (x, y, 1)
            
            # 确保数组是连续的内存块
            image_array = np.ascontiguousarray(image_array.astype(np.float32))
            
            # 创建VTK图像数据
            image_data = vtk.vtkImageData()
            
            # 设置维度
            if image_array.ndim == 3:
                dims = image_array.shape
            else:
                # 对于2D数据，添加一个维度
                dims = (image_array.shape[0], image_array.shape[1], 1)
            
            image_data.SetDimensions(dims)
            
            # 设置空间信息
            pixel_spacing = self.dicom_parser.pixel_spacing
            if pixel_spacing is not None and len(pixel_spacing) >= 2:
                spacing = (
                    float(pixel_spacing[0]),
                    float(pixel_spacing[1]),
                    float(self.dicom_parser.slice_thickness)
                )
            else:
                spacing = (1.0, 1.0, float(self.dicom_parser.slice_thickness))
            
            image_data.SetSpacing(spacing)
            
            # 设置原点
            image_position = self.dicom_parser.image_position
            if image_position is not None and len(image_position) >= 3:
                origin = (
                    float(image_position[0]),
                    float(image_position[1]),
                    float(image_position[2])
                )
            else:
                origin = (0.0, 0.0, 0.0)
            
            image_data.SetOrigin(origin)
            
            # 使用vtk.util.numpy_support将numpy数组转换为VTK数组
            # 这是最高效的方式，避免了三重循环
            vtk_data_array = numpy_support.numpy_to_vtk(
                image_array.ravel(),
                deep=True,
                array_type=vtk.VTK_FLOAT
            )
            
            # 设置标量数据
            image_data.GetPointData().SetScalars(vtk_data_array)
            
            print(f"成功创建VTK图像数据，维度: {dims}, 间距: {spacing}, 原点: {origin}")
            
            return image_data
            
        except Exception as e:
            print(f"创建VTK图像数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def setup_volume_rendering(self, render_window_interactor: QVTKRenderWindowInteractor):
        """
        设置体素渲染

        参数:
            render_window_interactor: Qt-VTK交互器
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        print("VTK图像数据创建成功，正在设置渲染...")

        # 设置渲染器
        self.render_window = render_window_interactor.GetRenderWindow()
        
        # 清除之前的渲染器
        self.render_window.GetRenderers().RemoveAllItems()
        
        self.renderer = vtk.vtkRenderer()
        self.render_window.AddRenderer(self.renderer)
        self.interactor = render_window_interactor

        # 创建体素映射器
        self.volume_mapper = vtk.vtkSmartVolumeMapper()
        self.volume_mapper.SetInputData(self.volume)

        # 创建体素属性
        self.volume_property = vtk.vtkVolumeProperty()
        self.volume_property.ShadeOn()
        self.volume_property.SetInterpolationTypeToLinear()

        # 创建颜色传输函数
        color_transfer_function = vtk.vtkColorTransferFunction()

        # 获取数据范围
        min_val, max_val = self.dicom_parser.get_min_max()
        print(f"数据范围: {min_val} 到 {max_val}")

        # 设置CT窗口窗宽窗位相关的颜色映射
        # 使用灰度映射
        color_transfer_function.AddRGBPoint(min_val, 0.0, 0.0, 0.0)
        color_transfer_function.AddRGBPoint(max_val, 1.0, 1.0, 1.0)

        self.volume_property.SetColor(color_transfer_function)

        # 创建不透明度传输函数
        opacity_transfer_function = vtk.vtkPiecewiseFunction()
        opacity_transfer_function.AddPoint(min_val, 0.0)
        opacity_transfer_function.AddPoint(min_val + (max_val - min_val) * 0.3, 0.0)
        opacity_transfer_function.AddPoint(max_val, 1.0)

        self.volume_property.SetScalarOpacity(opacity_transfer_function)

        # 创建体素
        volume = vtk.vtkVolume()
        volume.SetMapper(self.volume_mapper)
        volume.SetProperty(self.volume_property)

        # 添加到渲染器
        self.renderer.AddVolume(volume)
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        # 重置相机
        print("正在重置相机...")
        self.renderer.ResetCamera()

        # 初始化交互器
        print("正在初始化交互器...")
        self.interactor.Initialize()

        # 设置交互风格
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(style)

        # 渲染
        print("正在渲染...")
        self.render_window.Render()
        print("体素渲染设置完成！")

    def setup_isosurface(self, render_window_interactor: QVTKRenderWindowInteractor, isovalue: float = 100.0):
        """
        设置等值面渲染

        参数:
            render_window_interactor: Qt-VTK交互器
            isovalue: 等值面值
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        self.isovalue = isovalue

        # 设置渲染器
        self.render_window = render_window_interactor.GetRenderWindow()
        
        # 清除之前的渲染器
        self.render_window.GetRenderers().RemoveAllItems()
        
        self.renderer = vtk.vtkRenderer()
        self.render_window.AddRenderer(self.renderer)
        self.interactor = render_window_interactor

        # 创建等值面提取器
        print(f"正在创建等值面，等值面值: {isovalue}...")
        contour = vtk.vtkContourFilter()
        contour.SetInputData(self.volume)
        contour.SetValue(0, isovalue)

        # 创建映射器
        self.isosurface_mapper = vtk.vtkPolyDataMapper()
        self.isosurface_mapper.SetInputConnection(contour.GetOutputPort())
        self.isosurface_mapper.ScalarVisibilityOff()

        # 创建演员
        self.isosurface_actor = vtk.vtkActor()
        self.isosurface_actor.SetMapper(self.isosurface_mapper)

        # 设置属性
        property = self.isosurface_actor.GetProperty()
        property.SetColor(0.8, 0.6, 0.4)
        property.SetOpacity(1.0)
        property.BackfaceCullingOff()

        # 添加到渲染器
        self.renderer.AddActor(self.isosurface_actor)
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        # 重置相机
        print("正在重置相机...")
        self.renderer.ResetCamera()

        # 初始化交互器
        print("正在初始化交互器...")
        self.interactor.Initialize()

        # 设置交互风格
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(style)

        # 渲染
        print("正在渲染...")
        self.render_window.Render()
        print("等值面渲染设置完成！")

    def update_isosurface(self, isovalue: float):
        """
        更新等值面值

        参数:
            isovalue: 新的等值面值
        """
        if not VTK_AVAILABLE or self.isosurface_mapper is None:
            return

        self.isovalue = isovalue
        print(f"更新等值面值为: {isovalue}")

        # 重新创建等值面
        contour = vtk.vtkContourFilter()
        contour.SetInputData(self.volume)
        contour.SetValue(0, isovalue)

        self.isosurface_mapper.SetInputConnection(contour.GetOutputPort())

        if self.render_window is not None:
            self.render_window.Render()

    def setup_multiplanar(self, render_window_interactor: QVTKRenderWindowInteractor):
        """
        设置多平面重建（MPR）

        参数:
            render_window_interactor: Qt-VTK交互器
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        # 设置渲染器
        self.render_window = render_window_interactor.GetRenderWindow()
        
        # 清除之前的渲染器
        self.render_window.GetRenderers().RemoveAllItems()
        
        self.renderer = vtk.vtkRenderer()
        self.render_window.AddRenderer(self.renderer)
        self.interactor = render_window_interactor

        # 获取数据范围
        extent = self.volume.GetExtent()
        x_min, x_max = extent[0], extent[1]
        y_min, y_max = extent[2], extent[3]
        z_min, z_max = extent[4], extent[5]
        
        print(f"数据范围: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}], z=[{z_min}, {z_max}]")

        # 轴状面（Axial）- Z平面
        axial_slice = int(z_min + (z_max - z_min) * self.slice_positions[2])
        print(f"创建轴状面，切片索引: {axial_slice}")
        axial_plane = vtk.vtkImagePlaneWidget()
        axial_plane.SetInteractor(self.interactor)
        axial_plane.SetInputData(self.volume)
        axial_plane.SetPlaneOrientationToZAxes()
        axial_plane.SetSliceIndex(axial_slice)
        axial_plane.On()
        axial_plane.InteractionOn()

        # 矢状面（Sagittal）- X平面
        sagittal_slice = int(x_min + (x_max - x_min) * self.slice_positions[0])
        print(f"创建矢状面，切片索引: {sagittal_slice}")
        sagittal_plane = vtk.vtkImagePlaneWidget()
        sagittal_plane.SetInteractor(self.interactor)
        sagittal_plane.SetInputData(self.volume)
        sagittal_plane.SetPlaneOrientationToXAxes()
        sagittal_plane.SetSliceIndex(sagittal_slice)
        sagittal_plane.On()
        sagittal_plane.InteractionOn()

        # 冠状面（Coronal）- Y平面
        coronal_slice = int(y_min + (y_max - y_min) * self.slice_positions[1])
        print(f"创建冠状面，切片索引: {coronal_slice}")
        coronal_plane = vtk.vtkImagePlaneWidget()
        coronal_plane.SetInteractor(self.interactor)
        coronal_plane.SetInputData(self.volume)
        coronal_plane.SetPlaneOrientationToYAxes()
        coronal_plane.SetSliceIndex(coronal_slice)
        coronal_plane.On()
        coronal_plane.InteractionOn()

        # 保存引用
        self.axial_image_actor = axial_plane
        self.sagittal_image_actor = sagittal_plane
        self.coronal_image_actor = coronal_plane

        # 设置背景
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        # 重置相机
        print("正在重置相机...")
        self.renderer.ResetCamera()

        # 初始化交互器
        print("正在初始化交互器...")
        self.interactor.Initialize()

        # 设置交互风格
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(style)

        # 渲染
        print("正在渲染...")
        self.render_window.Render()
        print("多平面重建设置完成！")

    def update_window_level(self, window_level: float, window_center: float):
        """
        更新窗宽窗位

        参数:
            window_level: 窗宽
            window_center: 窗位
        """
        if not VTK_AVAILABLE:
            return

        self.window_level = window_level
        self.window_center = window_center
        print(f"更新窗宽窗位: 窗宽={window_level}, 窗位={window_center}")

        if self.render_window is not None:
            self.render_window.Render()

    def render(self):
        """渲染场景"""
        if self.render_window is not None:
            self.render_window.Render()

    def reset_camera(self):
        """重置相机"""
        if self.renderer is not None:
            self.renderer.ResetCamera()
            if self.render_window is not None:
                self.render_window.Render()
