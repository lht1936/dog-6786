import os
import pydicom
import numpy as np
from typing import List, Tuple, Optional


class DICOMParser:
    """DICOM文件解析器，用于解析医学影像文件"""

    def __init__(self):
        """初始化DICOM解析器"""
        self.patient_id = None
        self.patient_name = None
        self.study_date = None
        self.modality = None
        self.rows = 0
        self.columns = 0
        self.slices = 0
        self.pixel_spacing = None
        self.slice_thickness = None
        self.image_position = None
        self.image_orientation = None
        self.image_array = None
        self.series_instance_uid = None
        self.sop_instance_uids = []

    def parse_file(self, file_path: str) -> bool:
        """
        解析单个DICOM文件

        参数:
            file_path: DICOM文件路径

        返回:
            解析是否成功
        """
        try:
            ds = pydicom.dcmread(file_path)

            # 提取基本信息
            self.patient_id = getattr(ds, 'PatientID', 'Unknown')
            self.patient_name = getattr(ds, 'PatientName', 'Unknown')
            self.study_date = getattr(ds, 'StudyDate', 'Unknown')
            self.modality = getattr(ds, 'Modality', 'Unknown')

            # 提取图像尺寸
            self.rows = int(getattr(ds, 'Rows', 0))
            self.columns = int(getattr(ds, 'Columns', 0))
            self.slices = 1

            # 提取空间信息
            self.pixel_spacing = getattr(ds, 'PixelSpacing', [1.0, 1.0])
            self.slice_thickness = float(getattr(ds, 'SliceThickness', 1.0))
            self.image_position = getattr(ds, 'ImagePositionPatient', [0.0, 0.0, 0.0])
            self.image_orientation = getattr(ds, 'ImageOrientationPatient', [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

            # 提取图像数据
            self.image_array = self._process_pixel_data(ds)

            # 提取UID信息
            self.series_instance_uid = getattr(ds, 'SeriesInstanceUID', 'Unknown')
            self.sop_instance_uids = [getattr(ds, 'SOPInstanceUID', 'Unknown')]

            return True
        except Exception as e:
            print(f"解析DICOM文件失败: {e}")
            return False

    def parse_directory(self, directory_path: str) -> bool:
        """
        解析目录中的所有DICOM文件（支持3D数据集）

        参数:
            directory_path: 包含DICOM文件的目录路径

        返回:
            解析是否成功
        """
        try:
            # 获取目录中的所有DICOM文件
            dicom_files = []
            for root, dirs, files in os.walk(directory_path):
                for file in files:
                    if file.lower().endswith('.dcm') or self._is_dicom_file(os.path.join(root, file)):
                        dicom_files.append(os.path.join(root, file))

            if not dicom_files:
                print(f"在目录 {directory_path} 中未找到DICOM文件")
                return False

            # 解析所有DICOM文件
            datasets = []
            for file_path in dicom_files:
                try:
                    ds = pydicom.dcmread(file_path)
                    datasets.append(ds)
                except Exception as e:
                    print(f"跳过无效的DICOM文件 {file_path}: {e}")

            if not datasets:
                print("无法解析任何DICOM文件")
                return False

            # 按Z轴位置排序（假设是轴向扫描）
            datasets = self._sort_datasets(datasets)

            # 提取基本信息（从第一个文件）
            first_ds = datasets[0]
            self.patient_id = getattr(first_ds, 'PatientID', 'Unknown')
            self.patient_name = getattr(first_ds, 'PatientName', 'Unknown')
            self.study_date = getattr(first_ds, 'StudyDate', 'Unknown')
            self.modality = getattr(first_ds, 'Modality', 'Unknown')

            # 提取图像尺寸
            self.rows = int(getattr(first_ds, 'Rows', 0))
            self.columns = int(getattr(first_ds, 'Columns', 0))
            self.slices = len(datasets)

            # 提取空间信息
            self.pixel_spacing = getattr(first_ds, 'PixelSpacing', [1.0, 1.0])
            self.slice_thickness = float(getattr(first_ds, 'SliceThickness', 1.0))
            self.image_position = getattr(first_ds, 'ImagePositionPatient', [0.0, 0.0, 0.0])
            self.image_orientation = getattr(first_ds, 'ImageOrientationPatient', [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

            # 提取UID信息
            self.series_instance_uid = getattr(first_ds, 'SeriesInstanceUID', 'Unknown')
            self.sop_instance_uids = [getattr(ds, 'SOPInstanceUID', f'Unknown_{i}') for i, ds in enumerate(datasets)]

            # 提取3D图像数据
            self.image_array = self._build_3d_array(datasets)

            return True
        except Exception as e:
            print(f"解析DICOM目录失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _is_dicom_file(self, file_path: str) -> bool:
        """
        检查文件是否为DICOM文件

        参数:
            file_path: 文件路径

        返回:
            是否为DICOM文件
        """
        try:
            # 尝试读取文件前128字节和"DICM"前缀
            with open(file_path, 'rb') as f:
                f.seek(128)
                prefix = f.read(4)
                return prefix == b'DICM'
        except Exception:
            return False

    def _sort_datasets(self, datasets: List[pydicom.Dataset]) -> List[pydicom.Dataset]:
        """
        按Z轴位置对DICOM数据集进行排序

        参数:
            datasets: DICOM数据集列表

        返回:
            排序后的数据集列表
        """
        # 尝试按InstanceNumber排序
        if hasattr(datasets[0], 'InstanceNumber'):
            datasets.sort(key=lambda x: int(getattr(x, 'InstanceNumber', 0)))
            return datasets

        # 尝试按ImagePositionPatient的Z坐标排序
        if hasattr(datasets[0], 'ImagePositionPatient'):
            datasets.sort(key=lambda x: float(getattr(x, 'ImagePositionPatient', [0, 0, 0])[2]))
            return datasets

        # 尝试按SliceLocation排序
        if hasattr(datasets[0], 'SliceLocation'):
            datasets.sort(key=lambda x: float(getattr(x, 'SliceLocation', 0)))
            return datasets

        # 默认不排序
        return datasets

    def _process_pixel_data(self, dataset: pydicom.Dataset) -> np.ndarray:
        """
        处理DICOM像素数据

        参数:
            dataset: DICOM数据集

        返回:
            处理后的像素数组
        """
        # 获取原始像素数据
        pixel_array = dataset.pixel_array.astype(np.float32)

        # 应用Rescale Slope和Rescale Intercept（如果存在）
        rescale_slope = float(getattr(dataset, 'RescaleSlope', 1.0))
        rescale_intercept = float(getattr(dataset, 'RescaleIntercept', 0.0))

        if rescale_slope != 1.0 or rescale_intercept != 0.0:
            pixel_array = pixel_array * rescale_slope + rescale_intercept

        return pixel_array

    def _build_3d_array(self, datasets: List[pydicom.Dataset]) -> np.ndarray:
        """
        从多个DICOM数据集构建3D数组

        参数:
            datasets: DICOM数据集列表

        返回:
            3D图像数组 (slices, rows, columns)
        """
        # 获取第一个数据集的尺寸
        rows = int(getattr(datasets[0], 'Rows', 0))
        columns = int(getattr(datasets[0], 'Columns', 0))
        slices = len(datasets)

        # 初始化3D数组
        image_3d = np.zeros((slices, rows, columns), dtype=np.float32)

        # 填充每个切片
        for i, dataset in enumerate(datasets):
            image_3d[i] = self._process_pixel_data(dataset)

        return image_3d

    def get_slice(self, slice_index: int) -> np.ndarray:
        """
        获取指定索引的切片

        参数:
            slice_index: 切片索引

        返回:
            切片数组
        """
        if self.image_array is None:
            return None

        if self.slices == 1:
            # 单文件情况
            return self.image_array
        else:
            # 3D数据集
            if 0 <= slice_index < self.slices:
                return self.image_array[slice_index]
            return None

    def get_min_max(self) -> Tuple[float, float]:
        """
        获取图像数据的最小值和最大值

        返回:
            (最小值, 最大值)
        """
        if self.image_array is None:
            return (0.0, 0.0)

        return (float(self.image_array.min()), float(self.image_array.max()))

    def get_info(self) -> dict:
        """
        获取DICOM文件的基本信息

        返回:
            包含DICOM信息的字典
        """
        return {
            'patient_id': self.patient_id,
            'patient_name': str(self.patient_name) if self.patient_name else 'Unknown',
            'study_date': self.study_date,
            'modality': self.modality,
            'rows': self.rows,
            'columns': self.columns,
            'slices': self.slices,
            'pixel_spacing': self.pixel_spacing,
            'slice_thickness': self.slice_thickness,
            'image_position': self.image_position,
            'image_orientation': self.image_orientation,
            'series_instance_uid': self.series_instance_uid
        }
