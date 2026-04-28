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
        self.vtk_widget = None

        self.isosurface_actor = None
        self.isosurface_mapper = None

        self.axial_image_actor = None
        self.sagittal_image_actor = None
        self.coronal_image_actor = None

        self.slice_positions = [0.5, 0.5, 0.5]  # 三个平面的位置（归一化）
        self.window_level = 2000
        self.window_center = 0
        self.isovalue = 100
        
        # 标记是否已初始化
        self._initialized = False

    def set_dicom_data(self, dicom_parser: DICOMParser):
        """
        设置DICOM数据

        参数:
            dicom_parser: 已解析的DICOM解析器对象
        """
        self.dicom_parser = dicom_parser

    def set_vtk_widget(self, vtk_widget: QVTKRenderWindowInteractor):
        """
        设置VTK组件

        参数:
            vtk_widget: Qt-VTK交互器
        """
        self.vtk_widget = vtk_widget
        self.render_window = vtk_widget.GetRenderWindow()
        self.interactor = vtk_widget
        
        # 确保渲染器存在
        if self.renderer is None:
            self.renderer = vtk.vtkRenderer()
            self.render_window.AddRenderer(self.renderer)
            self.renderer.SetBackground(0.1, 0.1, 0.1)
        
        # 初始化交互器（只执行一次）
        if not self._initialized:
            print("初始化VTK交互器...")
            style = vtk.vtkInteractorStyleTrackballCamera()
            self.interactor.SetInteractorStyle(style)
            self.interactor.Initialize()
            self._initialized = True
            print("VTK交互器初始化完成")

    def _create_volume_data(self) -> Optional[vtk.vtkImageData]:
        """
        从DICOM数据创建VTK图像数据（优化版本）

        返回:
            VTK图像数据对象
        """
        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: DICOM数据为空")
            return None

        try:
            # 获取numpy数组
            image_array = self.dicom_parser.image_array
            
            print(f"原始数组形状: {image_array.shape}, 维度: {image_array.ndim}")
            print(f"数据类型: {image_array.dtype}")
            print(f"数据范围: {image_array.min()} 到 {image_array.max()}")
            
            # 处理不同维度的数组
            if image_array.ndim == 2:
                # 2D数据：添加z维度
                print("处理2D数据，添加z维度...")
                image_array = np.expand_dims(image_array, axis=0)  # (1, rows, columns)
                # 转置为 (columns, rows, 1)
                image_array = np.transpose(image_array, (2, 1, 0))
            elif image_array.ndim == 3:
                # 3D数据：原始形状 (slices, rows, columns) = (z, y, x)
                # VTK期望 (x, y, z) = (columns, rows, slices)
                print("处理3D数据，调整维度顺序...")
                # 从 (z, y, x) 转置为 (x, y, z)
                image_array = np.transpose(image_array, (2, 1, 0))
            else:
                print(f"错误: 不支持的数组维度: {image_array.ndim}")
                return None
            
            print(f"处理后数组形状: {image_array.shape}")
            
            # 确保数组是连续的内存块
            image_array = np.ascontiguousarray(image_array.astype(np.float32))
            
            # 创建VTK图像数据
            image_data = vtk.vtkImageData()
            
            # 设置维度
            dims = image_array.shape
            image_data.SetDimensions(dims)
            print(f"设置VTK维度: {dims}")
            
            # 设置空间信息
            pixel_spacing = self.dicom_parser.pixel_spacing
            slice_thickness = self.dicom_parser.slice_thickness
            
            if pixel_spacing is not None and len(pixel_spacing) >= 2:
                spacing = (
                    float(pixel_spacing[0]),
                    float(pixel_spacing[1]),
                    float(slice_thickness)
                )
            else:
                spacing = (1.0, 1.0, float(slice_thickness))
            
            image_data.SetSpacing(spacing)
            print(f"设置间距: {spacing}")
            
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
            print(f"设置原点: {origin}")
            
            # 使用vtk.util.numpy_support将numpy数组转换为VTK数组
            # 这是最高效的方式
            print("转换numpy数组到VTK数组...")
            vtk_data_array = numpy_support.numpy_to_vtk(
                image_array.ravel(),
                deep=True,
                array_type=vtk.VTK_FLOAT
            )
            
            # 设置标量数据
            print("设置标量数据...")
            image_data.GetPointData().SetScalars(vtk_data_array)
            
            # 验证数据
            scalar_range = image_data.GetScalarRange()
            print(f"VTK数据范围: {scalar_range}")
            
            print(f"成功创建VTK图像数据!")
            
            return image_data
            
        except Exception as e:
            print(f"创建VTK图像数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def clear_renderer(self):
        """清除渲染器中的所有内容"""
        if self.renderer is not None:
            print("清除渲染器...")
            # 移除所有演员和体素
            self.renderer.RemoveAllViewProps()
            
            # 重置相机
            self.renderer.ResetCamera()
            
            if self.render_window is not None:
                self.render_window.Render()
            print("渲染器已清除")

    def setup_volume_rendering(self):
        """
        设置体素渲染
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        if self.renderer is None:
            print("错误: 渲染器未初始化")
            return

        # 清除之前的内容
        self.clear_renderer()

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        print("VTK图像数据创建成功，正在设置体素渲染...")

        # 创建体素映射器
        print("创建体素映射器...")
        self.volume_mapper = vtk.vtkSmartVolumeMapper()
        self.volume_mapper.SetInputData(self.volume)
        
        # 设置渲染模式
        self.volume_mapper.SetRequestedRenderModeToGPU()
        print("体素映射器创建完成")

        # 创建体素属性
        print("创建体素属性...")
        self.volume_property = vtk.vtkVolumeProperty()
        
        # 启用阴影
        self.volume_property.ShadeOn()
        
        # 设置插值类型
        self.volume_property.SetInterpolationTypeToLinear()
        
        # 设置环境光、漫反射、高光
        self.volume_property.SetAmbient(0.1)
        self.volume_property.SetDiffuse(0.9)
        self.volume_property.SetSpecular(0.2)
        self.volume_property.SetSpecularPower(10.0)
        
        print("体素属性创建完成")

        # 获取数据范围
        min_val, max_val = self.dicom_parser.get_min_max()
        print(f"数据范围: {min_val} 到 {max_val}")
        
        # 对于CT数据，我们通常关心的是HU值
        # 空气: -1000, 水: 0, 骨骼: 1000+
        # 我们需要设置合适的颜色和不透明度映射
        
        # 创建颜色传输函数
        print("创建颜色传输函数...")
        color_transfer_function = vtk.vtkColorTransferFunction()
        
        # 设置灰度映射
        # 对于CT数据，我们使用窗口窗位的概念
        # 这里我们使用自适应的颜色映射
        color_transfer_function.AddRGBPoint(min_val, 0.0, 0.0, 0.0)
        color_transfer_function.AddRGBPoint(max_val, 1.0, 1.0, 1.0)
        
        self.volume_property.SetColor(color_transfer_function)
        print("颜色传输函数设置完成")

        # 创建不透明度传输函数
        print("创建不透明度传输函数...")
        opacity_transfer_function = vtk.vtkPiecewiseFunction()
        
        # 对于CT数据，我们希望：
        # - 低值（空气）完全透明
        # - 中等值（软组织）半透明
        # - 高值（骨骼）不透明
        
        # 计算关键点
        value_range = max_val - min_val
        
        # 完全透明区域（低值）
        opacity_transfer_function.AddPoint(min_val, 0.0)
        
        # 开始出现的区域
        opacity_transfer_function.AddPoint(
            min_val + value_range * 0.2, 
            0.0
        )
        
        # 逐渐增加不透明度
        opacity_transfer_function.AddPoint(
            min_val + value_range * 0.5, 
            0.2
        )
        
        # 高值区域更不透明
        opacity_transfer_function.AddPoint(
            min_val + value_range * 0.8, 
            0.8
        )
        
        # 最大值完全不透明
        opacity_transfer_function.AddPoint(max_val, 1.0)
        
        self.volume_property.SetScalarOpacity(opacity_transfer_function)
        print("不透明度传输函数设置完成")

        # 创建体素
        print("创建体素...")
        volume = vtk.vtkVolume()
        volume.SetMapper(self.volume_mapper)
        volume.SetProperty(self.volume_property)
        print("体素创建完成")

        # 添加到渲染器
        print("添加体素到渲染器...")
        self.renderer.AddVolume(volume)
        
        # 设置背景
        self.renderer.SetBackground(0.1, 0.1, 0.1)
        print("体素已添加到渲染器")

        # 重置相机
        print("重置相机...")
        self.renderer.ResetCamera()
        
        # 调整相机位置以获得更好的初始视图
        camera = self.renderer.GetActiveCamera()
        camera.Elevation(30)
        camera.Azimuth(30)
        
        print("相机已重置")

        # 渲染
        print("正在渲染...")
        if self.render_window is not None:
            self.render_window.Render()
        print("体素渲染设置完成！")

    def setup_isosurface(self, isovalue: float = 100.0):
        """
        设置等值面渲染

        参数:
            isovalue: 等值面值
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        if self.renderer is None:
            print("错误: 渲染器未初始化")
            return

        # 清除之前的内容
        self.clear_renderer()

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        self.isovalue = isovalue

        # 创建等值面提取器
        print(f"正在创建等值面，等值面值: {isovalue}...")
        contour = vtk.vtkContourFilter()
        contour.SetInputData(self.volume)
        contour.SetValue(0, isovalue)
        
        # 计算法线以获得更好的视觉效果
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(contour.GetOutputPort())
        normals.SetFeatureAngle(60.0)

        # 创建映射器
        print("创建等值面映射器...")
        self.isosurface_mapper = vtk.vtkPolyDataMapper()
        self.isosurface_mapper.SetInputConnection(normals.GetOutputPort())
        self.isosurface_mapper.ScalarVisibilityOff()
        print("等值面映射器创建完成")

        # 创建演员
        print("创建等值面演员...")
        self.isosurface_actor = vtk.vtkActor()
        self.isosurface_actor.SetMapper(self.isosurface_mapper)

        # 设置属性
        property = self.isosurface_actor.GetProperty()
        property.SetColor(0.8, 0.6, 0.4)  # 肤色
        property.SetOpacity(1.0)
        property.BackfaceCullingOff()
        
        # 设置光照属性
        property.SetAmbient(0.1)
        property.SetDiffuse(0.9)
        property.SetSpecular(0.2)
        property.SetSpecularPower(10.0)
        
        print("等值面演员创建完成")

        # 添加到渲染器
        print("添加等值面到渲染器...")
        self.renderer.AddActor(self.isosurface_actor)
        self.renderer.SetBackground(0.1, 0.1, 0.1)
        print("等值面已添加到渲染器")

        # 重置相机
        print("重置相机...")
        self.renderer.ResetCamera()
        
        # 调整相机位置
        camera = self.renderer.GetActiveCamera()
        camera.Elevation(30)
        camera.Azimuth(30)
        
        print("相机已重置")

        # 渲染
        print("正在渲染...")
        if self.render_window is not None:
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
        
        # 计算法线
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(contour.GetOutputPort())
        normals.SetFeatureAngle(60.0)

        self.isosurface_mapper.SetInputConnection(normals.GetOutputPort())

        if self.render_window is not None:
            self.render_window.Render()

    def setup_multiplanar(self):
        """
        设置多平面重建（MPR）
        """
        if not VTK_AVAILABLE:
            print("错误: VTK不可用")
            return

        if self.dicom_parser is None or self.dicom_parser.image_array is None:
            print("错误: 没有DICOM数据")
            return

        if self.renderer is None:
            print("错误: 渲染器未初始化")
            return

        if self.interactor is None:
            print("错误: 交互器未初始化")
            return

        # 清除之前的内容
        self.clear_renderer()

        # 创建VTK图像数据
        print("正在创建VTK图像数据...")
        self.volume = self._create_volume_data()
        if self.volume is None:
            print("错误: 无法创建VTK图像数据")
            return

        # 获取数据范围
        extent = self.volume.GetExtent()
        x_min, x_max = extent[0], extent[1]
        y_min, y_max = extent[2], extent[3]
        z_min, z_max = extent[4], extent[5]
        
        print(f"数据范围: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}], z=[{z_min}, {z_max}]")

        # 获取数据范围用于窗宽窗位
        scalar_range = self.volume.GetScalarRange()
        print(f"标量范围: {scalar_range}")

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
        print("重置相机...")
        self.renderer.ResetCamera()
        
        # 调整相机位置以获得更好的初始视图
        camera = self.renderer.GetActiveCamera()
        camera.Elevation(30)
        camera.Azimuth(30)
        
        print("相机已重置")

        # 渲染
        print("正在渲染...")
        if self.render_window is not None:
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

        # 这里可以实现更复杂的窗宽窗位调整逻辑
        # 对于体素渲染，我们可以调整颜色和不透明度传输函数
        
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
            
            # 调整相机位置
            camera = self.renderer.GetActiveCamera()
            camera.Elevation(30)
            camera.Azimuth(30)
            
            if self.render_window is not None:
                self.render_window.Render()
