import sys
import os
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QMenuBar, QMenu, QStatusBar, QToolBar, QSplitter, QGroupBox,
    QLabel, QPushButton, QSlider, QComboBox, QTextEdit, QFileDialog,
    QMessageBox, QSpinBox, QDoubleSpinBox, QFrame, QProgressBar
)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QTimer
from PySide6.QtGui import QAction, QIcon

try:
    from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False
    print("警告: VTK未安装，3D可视化功能将不可用")

from dicom_parser import DICOMParser
from visualizer import VolumeVisualizer


class DICOMLoaderWorker(QObject):
    """DICOM数据加载工作线程"""
    
    # 信号定义
    finished = Signal(bool, str)  # (成功, 消息)
    progress = Signal(int, str)   # (进度, 消息)
    
    def __init__(self, dicom_parser: DICOMParser, file_path: str = None, dir_path: str = None):
        """
        初始化加载器
        
        参数:
            dicom_parser: DICOM解析器
            file_path: 单个文件路径
            dir_path: 目录路径
        """
        super().__init__()
        self.dicom_parser = dicom_parser
        self.file_path = file_path
        self.dir_path = dir_path
    
    def run(self):
        """执行加载操作"""
        try:
            if self.file_path:
                self.progress.emit(10, "正在解析DICOM文件...")
                print(f"开始解析文件: {self.file_path}")
                
                success = self.dicom_parser.parse_file(self.file_path)
                
                if success:
                    self.progress.emit(100, "DICOM文件解析完成")
                    print(f"DICOM文件解析成功: {self.dicom_parser.rows}x{self.dicom_parser.columns}x{self.dicom_parser.slices}")
                    self.finished.emit(True, f"已加载文件: {os.path.basename(self.file_path)}")
                else:
                    self.finished.emit(False, f"无法解析DICOM文件: {self.file_path}")
                    
            elif self.dir_path:
                self.progress.emit(10, "正在扫描DICOM目录...")
                print(f"开始解析目录: {self.dir_path}")
                
                success = self.dicom_parser.parse_directory(self.dir_path)
                
                if success:
                    self.progress.emit(100, "DICOM目录解析完成")
                    print(f"DICOM目录解析成功: {self.dicom_parser.rows}x{self.dicom_parser.columns}x{self.dicom_parser.slices}")
                    self.finished.emit(True, f"已加载 {self.dicom_parser.slices} 个切片")
                else:
                    self.finished.emit(False, f"无法解析DICOM目录: {self.dir_path}")
            else:
                self.finished.emit(False, "未指定文件或目录")
                
        except Exception as e:
            import traceback
            error_msg = f"加载DICOM数据时出错: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            self.finished.emit(False, error_msg)


class VisualizationWorker(QObject):
    """可视化初始化工作线程"""
    
    # 信号定义
    finished = Signal(bool, str)  # (成功, 消息)
    progress = Signal(int, str)   # (进度, 消息)
    
    def __init__(self, visualizer: VolumeVisualizer, mode: str, 
                 vtk_widget: QVTKRenderWindowInteractor, isovalue: float = 100.0):
        """
        初始化可视化工作线程
        
        参数:
            visualizer: 可视化器
            mode: 可视化模式 (volume, isosurface, multiplanar)
            vtk_widget: VTK交互组件
            isovalue: 等值面值
        """
        super().__init__()
        self.visualizer = visualizer
        self.mode = mode
        self.vtk_widget = vtk_widget
        self.isovalue = isovalue
    
    def run(self):
        """执行可视化初始化"""
        try:
            self.progress.emit(10, "正在初始化可视化...")
            print(f"开始初始化可视化，模式: {self.mode}")
            
            # 注意：VTK的初始化需要在主线程中进行
            # 这里我们只发出信号，实际的初始化在主线程中执行
            self.progress.emit(50, "正在准备渲染数据...")
            
            # 由于VTK与Qt的集成需要在主线程中进行
            # 我们这里只准备数据，实际的渲染初始化在主线程中完成
            self.progress.emit(100, "可视化准备完成")
            
            self.finished.emit(True, f"可视化模式: {self.mode}")
            
        except Exception as e:
            import traceback
            error_msg = f"初始化可视化时出错: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            self.finished.emit(False, error_msg)


class DICOMViewer(QMainWindow):
    """DICOM医学影像3D查看器主窗口"""

    def __init__(self):
        """初始化主窗口"""
        super().__init__()

        # 初始化组件
        self.dicom_parser = DICOMParser()
        self.visualizer = VolumeVisualizer()
        self.current_visualization_mode = "volume"  # volume, isosurface, multiplanar
        
        # 线程相关
        self.loader_thread = None
        self.loader_worker = None
        self.vis_thread = None
        self.vis_worker = None

        # 设置窗口属性
        self.setWindowTitle("DICOM医学影像3D查看器")
        self.setGeometry(100, 100, 1400, 900)

        # 创建UI组件
        self.create_menu_bar()
        self.create_tool_bar()
        self.create_central_widget()
        self.create_status_bar()

        # 初始化状态
        self.update_ui_state()

    def create_menu_bar(self):
        """创建菜单栏"""
        menu_bar = self.menuBar()

        # 文件菜单
        file_menu = menu_bar.addMenu("文件(&F)")

        # 打开文件动作
        open_file_action = QAction("打开DICOM文件...", self)
        open_file_action.setShortcut("Ctrl+O")
        open_file_action.triggered.connect(self.open_file)
        file_menu.addAction(open_file_action)

        # 打开目录动作
        open_dir_action = QAction("打开DICOM目录...", self)
        open_dir_action.setShortcut("Ctrl+D")
        open_dir_action.triggered.connect(self.open_directory)
        file_menu.addAction(open_dir_action)

        file_menu.addSeparator()

        # 退出动作
        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 视图菜单
        view_menu = menu_bar.addMenu("视图(&V)")

        # 重置相机
        reset_camera_action = QAction("重置视图", self)
        reset_camera_action.setShortcut("R")
        reset_camera_action.triggered.connect(self.reset_camera)
        view_menu.addAction(reset_camera_action)

        # 帮助菜单
        help_menu = menu_bar.addMenu("帮助(&H)")

        # 关于动作
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def create_tool_bar(self):
        """创建工具栏"""
        # 主工具栏
        main_toolbar = self.addToolBar("主工具栏")
        main_toolbar.setMovable(False)

        # 打开文件按钮
        self.open_file_btn = QPushButton("打开文件")
        self.open_file_btn.clicked.connect(self.open_file)
        main_toolbar.addWidget(self.open_file_btn)

        # 打开目录按钮
        self.open_dir_btn = QPushButton("打开目录")
        self.open_dir_btn.clicked.connect(self.open_directory)
        main_toolbar.addWidget(self.open_dir_btn)

        main_toolbar.addSeparator()

        # 可视化模式标签
        mode_label = QLabel("可视化模式:")
        main_toolbar.addWidget(mode_label)

        # 可视化模式选择
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["体素渲染", "等值面", "多平面重建"])
        self.mode_combo.currentIndexChanged.connect(self.change_visualization_mode)
        self.mode_combo.setEnabled(False)
        main_toolbar.addWidget(self.mode_combo)

        main_toolbar.addSeparator()

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        main_toolbar.addWidget(self.progress_bar)

        # 重置视图按钮
        self.reset_btn = QPushButton("重置视图")
        self.reset_btn.clicked.connect(self.reset_camera)
        self.reset_btn.setEnabled(False)
        main_toolbar.addWidget(self.reset_btn)

    def create_central_widget(self):
        """创建中心部件"""
        # 创建主分割器
        main_splitter = QSplitter(Qt.Horizontal)

        # 左侧控制面板
        left_panel = self.create_control_panel()
        main_splitter.addWidget(left_panel)

        # 中间可视化区域
        central_panel = self.create_visualization_panel()
        main_splitter.addWidget(central_panel)

        # 右侧信息面板
        right_panel = self.create_info_panel()
        main_splitter.addWidget(right_panel)

        # 设置分割器比例
        main_splitter.setSizes([250, 800, 350])

        # 设置为中心部件
        self.setCentralWidget(main_splitter)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # 等值面控制组
        isosurface_group = QGroupBox("等值面控制")
        isosurface_layout = QVBoxLayout(isosurface_group)

        # 等值面值标签
        isovalue_label = QLabel("等值面值:")
        isosurface_layout.addWidget(isovalue_label)

        # 等值面值滑块
        self.isovalue_slider = QSlider(Qt.Horizontal)
        self.isovalue_slider.setRange(-1000, 3000)
        self.isovalue_slider.setValue(100)
        self.isovalue_slider.setEnabled(False)
        self.isovalue_slider.valueChanged.connect(self.update_isovalue)
        isosurface_layout.addWidget(self.isovalue_slider)

        # 等值面值数值显示
        isovalue_value_layout = QHBoxLayout()
        self.isovalue_spin = QSpinBox()
        self.isovalue_spin.setRange(-1000, 3000)
        self.isovalue_spin.setValue(100)
        self.isovalue_spin.setEnabled(False)
        self.isovalue_spin.valueChanged.connect(self.isovalue_slider.setValue)
        isovalue_value_layout.addWidget(QLabel("当前值:"))
        isovalue_value_layout.addWidget(self.isovalue_spin)
        isosurface_layout.addLayout(isovalue_value_layout)

        layout.addWidget(isosurface_group)

        # 窗宽窗位控制组
        window_level_group = QGroupBox("窗宽窗位控制")
        window_level_layout = QVBoxLayout(window_level_group)

        # 窗宽控制
        window_width_layout = QHBoxLayout()
        window_width_layout.addWidget(QLabel("窗宽:"))
        self.window_width_spin = QSpinBox()
        self.window_width_spin.setRange(1, 10000)
        self.window_width_spin.setValue(2000)
        self.window_width_spin.setEnabled(False)
        self.window_width_spin.valueChanged.connect(self.update_window_level)
        window_width_layout.addWidget(self.window_width_spin)
        window_level_layout.addLayout(window_width_layout)

        # 窗位控制
        window_center_layout = QHBoxLayout()
        window_center_layout.addWidget(QLabel("窗位:"))
        self.window_center_spin = QSpinBox()
        self.window_center_spin.setRange(-5000, 5000)
        self.window_center_spin.setValue(0)
        self.window_center_spin.setEnabled(False)
        self.window_center_spin.valueChanged.connect(self.update_window_level)
        window_center_layout.addWidget(self.window_center_spin)
        window_level_layout.addLayout(window_center_layout)

        layout.addWidget(window_level_group)

        # 切片导航组（对于多平面重建）
        slice_group = QGroupBox("切片导航")
        slice_layout = QVBoxLayout(slice_group)

        # 切片索引标签
        slice_label = QLabel("当前切片:")
        slice_layout.addWidget(slice_label)

        # 切片滑块
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.setEnabled(False)
        self.slice_slider.valueChanged.connect(self.update_slice)
        slice_layout.addWidget(self.slice_slider)

        # 切片数值显示
        slice_value_layout = QHBoxLayout()
        self.slice_spin = QSpinBox()
        self.slice_spin.setRange(0, 0)
        self.slice_spin.setEnabled(False)
        self.slice_spin.valueChanged.connect(self.slice_slider.setValue)
        slice_value_layout.addWidget(QLabel("切片:"))
        slice_value_layout.addWidget(self.slice_spin)
        self.slice_total_label = QLabel("/ 0")
        slice_value_layout.addWidget(self.slice_total_label)
        slice_layout.addLayout(slice_value_layout)

        layout.addWidget(slice_group)

        # 添加拉伸因子
        layout.addStretch()

        return panel

    def create_visualization_panel(self):
        """创建可视化面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        # 检查VTK是否可用
        if VTK_AVAILABLE:
            # 创建VTK渲染窗口交互器
            self.vtk_widget = QVTKRenderWindowInteractor(panel)
            layout.addWidget(self.vtk_widget)
        else:
            # 显示VTK不可用的提示
            error_label = QLabel("错误: VTK库未安装，无法进行3D可视化。\n\n请安装VTK库:\npip install vtk")
            error_label.setAlignment(Qt.AlignCenter)
            error_label.setStyleSheet("color: red; font-size: 14px;")
            layout.addWidget(error_label)
            self.vtk_widget = None

        return panel

    def create_info_panel(self):
        """创建信息面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # DICOM信息组
        dicom_info_group = QGroupBox("DICOM信息")
        dicom_info_layout = QVBoxLayout(dicom_info_group)

        # 信息文本编辑框
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setPlaceholderText("打开DICOM文件或目录后，这里将显示DICOM信息...")
        dicom_info_layout.addWidget(self.info_text)

        layout.addWidget(dicom_info_group)

        # 图像统计信息组
        stats_group = QGroupBox("图像统计")
        stats_layout = QVBoxLayout(stats_group)

        # 统计信息标签
        self.stats_label = QLabel("请先加载DICOM数据")
        self.stats_label.setAlignment(Qt.AlignLeft)
        stats_layout.addWidget(self.stats_label)

        layout.addWidget(stats_group)

        # 添加拉伸因子
        layout.addStretch()

        return panel

    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def update_ui_state(self):
        """更新UI状态"""
        has_data = self.dicom_parser.image_array is not None

        # 更新按钮状态
        self.mode_combo.setEnabled(has_data and VTK_AVAILABLE)
        self.reset_btn.setEnabled(has_data and VTK_AVAILABLE)

        # 更新切片控件
        if has_data:
            max_slice = self.dicom_parser.slices - 1
            self.slice_slider.setRange(0, max_slice)
            self.slice_spin.setRange(0, max_slice)
            self.slice_total_label.setText(f"/ {self.dicom_parser.slices}")
            self.slice_slider.setEnabled(True)
            self.slice_spin.setEnabled(True)
        else:
            self.slice_slider.setRange(0, 0)
            self.slice_spin.setRange(0, 0)
            self.slice_total_label.setText("/ 0")
            self.slice_slider.setEnabled(False)
            self.slice_spin.setEnabled(False)

        # 更新等值面控件
        self.isovalue_slider.setEnabled(
            has_data and self.current_visualization_mode == "isosurface"
        )
        self.isovalue_spin.setEnabled(
            has_data and self.current_visualization_mode == "isosurface"
        )

        # 更新窗宽窗位控件
        self.window_width_spin.setEnabled(has_data)
        self.window_center_spin.setEnabled(has_data)

    def set_ui_enabled(self, enabled: bool):
        """
        设置UI控件的启用状态
        
        参数:
            enabled: 是否启用
        """
        self.open_file_btn.setEnabled(enabled)
        self.open_dir_btn.setEnabled(enabled)
        
        # 只有在有数据时才启用这些控件
        if enabled and self.dicom_parser.image_array is not None:
            self.mode_combo.setEnabled(True)
            self.reset_btn.setEnabled(True)
            self.update_ui_state()
        else:
            self.mode_combo.setEnabled(False)
            self.reset_btn.setEnabled(False)

    def open_file(self):
        """打开DICOM文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择DICOM文件",
            "",
            "DICOM文件 (*.dcm);;所有文件 (*.*)"
        )

        if file_path:
            self.start_loading(file_path=file_path)

    def open_directory(self):
        """打开DICOM目录"""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "选择DICOM目录",
            "",
            QFileDialog.ShowDirsOnly
        )

        if dir_path:
            self.start_loading(dir_path=dir_path)

    def start_loading(self, file_path: str = None, dir_path: str = None):
        """
        开始加载DICOM数据
        
        参数:
            file_path: 文件路径
            dir_path: 目录路径
        """
        # 禁用UI
        self.set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        if file_path:
            self.status_bar.showMessage(f"正在加载文件: {os.path.basename(file_path)}")
        else:
            self.status_bar.showMessage(f"正在加载目录: {os.path.basename(dir_path)}")

        # 创建线程和工作者
        self.loader_thread = QThread()
        self.loader_worker = DICOMLoaderWorker(
            self.dicom_parser, 
            file_path=file_path, 
            dir_path=dir_path
        )
        
        # 移动工作者到线程
        self.loader_worker.moveToThread(self.loader_thread)
        
        # 连接信号
        self.loader_thread.started.connect(self.loader_worker.run)
        self.loader_worker.progress.connect(self.on_load_progress)
        self.loader_worker.finished.connect(self.on_load_finished)
        self.loader_worker.finished.connect(self.loader_thread.quit)
        self.loader_worker.finished.connect(self.loader_worker.deleteLater)
        self.loader_thread.finished.connect(self.loader_thread.deleteLater)
        
        # 启动线程
        self.loader_thread.start()

    def on_load_progress(self, progress: int, message: str):
        """
        加载进度更新
        
        参数:
            progress: 进度值 (0-100)
            message: 进度消息
        """
        self.progress_bar.setValue(progress)
        self.status_bar.showMessage(message)
        print(f"加载进度: {progress}% - {message}")

    def on_load_finished(self, success: bool, message: str):
        """
        加载完成
        
        参数:
            success: 是否成功
            message: 结果消息
        """
        self.progress_bar.setVisible(False)
        
        if success:
            self.status_bar.showMessage(message)
            self.on_dicom_loaded()
        else:
            self.status_bar.showMessage("加载失败")
            QMessageBox.critical(self, "错误", message)
        
        # 重新启用UI
        self.set_ui_enabled(True)

    def on_dicom_loaded(self):
        """DICOM数据加载完成后的处理"""
        # 更新UI状态
        self.update_ui_state()

        # 更新信息显示
        self.update_dicom_info()

        # 更新统计信息
        self.update_stats()

        # 设置可视化器数据
        self.visualizer.set_dicom_data(self.dicom_parser)

        # 初始化可视化（在主线程中执行）
        self.init_visualization()

    def update_dicom_info(self):
        """更新DICOM信息显示"""
        info = self.dicom_parser.get_info()

        info_text = f"""患者ID: {info['patient_id']}
患者姓名: {info['patient_name']}
检查日期: {info['study_date']}
检查类型: {info['modality']}

图像尺寸: {info['columns']} x {info['rows']}
切片数量: {info['slices']}

像素间距: {info['pixel_spacing']}
层厚: {info['slice_thickness']} mm

图像位置: {info['image_position']}
图像方向: {info['image_orientation']}

系列UID: {info['series_instance_uid']}
"""

        self.info_text.setPlainText(info_text)

    def update_stats(self):
        """更新统计信息"""
        min_val, max_val = self.dicom_parser.get_min_max()

        stats_text = f"""图像范围: {min_val:.1f} 到 {max_val:.1f}
图像尺寸: {self.dicom_parser.columns} x {self.dicom_parser.rows} x {self.dicom_parser.slices}
数据类型: {self.dicom_parser.image_array.dtype if self.dicom_parser.image_array is not None else '未知'}
"""

        self.stats_label.setText(stats_text)

    def init_visualization(self):
        """初始化可视化"""
        if not VTK_AVAILABLE or self.vtk_widget is None:
            print("VTK不可用，跳过可视化初始化")
            return

        if self.dicom_parser.image_array is None:
            print("没有DICOM数据，跳过可视化初始化")
            return

        print(f"开始初始化可视化，模式: {self.current_visualization_mode}")
        
        try:
            # 禁用UI
            self.set_ui_enabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            self.status_bar.showMessage("正在初始化可视化...")
            
            # 在主线程中执行可视化初始化
            # 因为VTK与Qt的集成需要在主线程中进行
            
            if self.current_visualization_mode == "volume":
                self.visualizer.setup_volume_rendering(self.vtk_widget)
            elif self.current_visualization_mode == "isosurface":
                self.visualizer.setup_isosurface(
                    self.vtk_widget,
                    self.isovalue_slider.value()
                )
            elif self.current_visualization_mode == "multiplanar":
                self.visualizer.setup_multiplanar(self.vtk_widget)
            
            # 渲染
            self.visualizer.render()
            
            # 完成
            self.progress_bar.setValue(100)
            self.status_bar.showMessage("可视化初始化完成")
            print("可视化初始化完成")
            
        except Exception as e:
            import traceback
            error_msg = f"初始化可视化时出错: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            self.status_bar.showMessage("可视化初始化失败")
            QMessageBox.critical(self, "错误", error_msg)
            
        finally:
            # 重新启用UI
            self.progress_bar.setVisible(False)
            self.set_ui_enabled(True)

    def change_visualization_mode(self, index):
        """
        改变可视化模式

        参数:
            index: 模式索引 (0=体素渲染, 1=等值面, 2=多平面重建)
        """
        modes = ["volume", "isosurface", "multiplanar"]
        self.current_visualization_mode = modes[index]

        # 更新UI状态
        self.update_ui_state()

        # 如果有数据，重新初始化可视化
        if self.dicom_parser.image_array is not None and VTK_AVAILABLE:
            self.init_visualization()

    def update_isovalue(self, value):
        """
        更新等值面值

        参数:
            value: 新的等值面值
        """
        if self.current_visualization_mode == "isosurface":
            self.visualizer.update_isosurface(value)

    def update_window_level(self):
        """更新窗宽窗位"""
        window_level = self.window_width_spin.value()
        window_center = self.window_center_spin.value()
        self.visualizer.update_window_level(window_level, window_center)

    def update_slice(self, value):
        """
        更新切片

        参数:
            value: 新的切片索引
        """
        # 这里可以添加切片更新的逻辑
        # 对于多平面重建，可以在这里更新平面位置
        pass

    def reset_camera(self):
        """重置相机"""
        self.visualizer.reset_camera()

    def show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self,
            "关于 DICOM医学影像3D查看器",
            """DICOM医学影像3D查看器 v1.0

基于 Python、PySide6、pydicom 和 VTK 开发

功能特点:
- 支持单个DICOM文件和DICOM目录加载
- 多种3D可视化模式：
  • 体素渲染
  • 等值面
  • 多平面重建
- 可调节等值面阈值
- 可调节窗宽窗位
- 显示DICOM元数据信息
- 多线程加载，避免UI阻塞

使用说明:
1. 点击"打开文件"或"打开目录"加载DICOM数据
2. 选择不同的可视化模式
3. 拖动鼠标旋转视图，滚轮缩放
4. 使用控制面板调整参数
"""
        )

    def closeEvent(self, event):
        """
        窗口关闭事件处理
        
        参数:
            event: 关闭事件
        """
        # 停止所有线程
        if self.loader_thread is not None and self.loader_thread.isRunning():
            self.loader_thread.quit()
            self.loader_thread.wait()
            
        if self.vis_thread is not None and self.vis_thread.isRunning():
            self.vis_thread.quit()
            self.vis_thread.wait()
        
        # 关闭VTK窗口
        if self.vtk_widget is not None:
            try:
                self.vtk_widget.close()
            except Exception:
                pass
        
        event.accept()


def main():
    """主函数"""
    # 创建应用
    app = QApplication(sys.argv)

    # 设置应用样式
    app.setStyle("Fusion")

    # 创建主窗口
    window = DICOMViewer()
    window.show()

    # 运行应用
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
