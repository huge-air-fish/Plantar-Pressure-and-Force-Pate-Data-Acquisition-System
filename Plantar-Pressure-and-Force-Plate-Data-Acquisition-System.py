# -*- coding: utf-8 -*-
"""
多传感器融合采集系统 (无IMU版)

该系统同步采集以下传感器数据：
1. 力传感器数据（2个送变器，16个通道）
2. 足部压力数据（左脚18个点，右脚18个点）

数据采集频率：50Hz（每20ms采集一次）
数据存储格式：将所有传感器数据存储在同一个CSV文件中，每个时间戳对应一行完整数据
"""

import serial
import threading
import csv
import time
import os
import datetime
import logging
import queue

# 全局配置
OUTPUT_DIR = "WCHEN"  # 固定输出文件夹名称
DEEPLEARNING_DIR = "WCHEN_10"  # 深度学习数据文件夹名称
SYNC_INTERVAL = 0.02  # 50Hz采集频率 (20ms)
GLOBAL_START_TIME = time.monotonic()  # 全局单调时钟基准时间
DATA_LOCK = threading.Lock()  # 数据操作线程锁
SAMPLE_QUEUE = queue.Queue(maxsize=1000)  # 数据队列
FORCE_SENSOR_MAX_RETRY = 1  # 力传感器最大重试次数
MODBUS_TIMEOUT = 0.02  # Modbus通信超时时间 (20ms)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger('MultiSensorSystem')


# ================================ 力传感器模块 ================================
class ForceSensorReader:
    """力传感器读取器 (优化版)"""

    def __init__(self, config=None):
        """初始化力传感器读取器"""
        self.logger = logging.getLogger('ForceSensorReader')
        self.config = config or self.default_config()
        self.modbus = None
        self.latest_data = {}
        self.running = False
        self.last_success_time = 0
        self.last_success_data = {}  # 最后成功读取的数据缓存

        # 初始化最后成功数据缓存
        for tx in self.config["transmitters"]:
            tx_id = tx["id"]
            self.last_success_data[f"tx{tx_id}"] = {
                i: {"raw_value": 0, "eng_value": 0.0} for i in range(8)
            }

    def default_config(self):
        """默认配置"""
        return {
            "port": "COM26",
            "baudrate": 115200,
            "bytesize": 8,
            "parity": 'N',
            "stopbits": 1,
            "timeout": MODBUS_TIMEOUT,
            "precision": 0.1,
            "transmitters": [
                {
                    "id": 1,
                    "name": "左送变器",
                    "start_register": 450,
                    "sensors": [
                        {"name": "左上传感器", "channels": [0, 1, 2]},
                        {"name": "左下传感器", "channels": [5, 6, 7]}
                    ]
                },
                {
                    "id": 2,
                    "name": "右送变器",
                    "start_register": 450,
                    "sensors": [
                        {"name": "右上传感器", "channels": [0, 1, 2]},
                        {"name": "右下传感器", "channels": [5, 6, 7]}
                    ]
                }
            ],
            "max_retry": FORCE_SENSOR_MAX_RETRY,
            "read_interval": 0.0  # 移除采集间隔等待
        }

    def is_connected(self):
        return self.modbus and self.modbus.is_connected()

    def combine_registers_to_int(self, high, low):
        """将两个16位寄存器值组合为32位整数"""
        combined_value = (high << 16) | low
        # 处理32位有符号整数
        if combined_value & 0x80000000:
            combined_value = -((combined_value ^ 0xFFFFFFFF) + 1)
        return combined_value

    def read_transmitter_data(self, transmitter_cfg):
        """读取单个送变器的传感器数据"""
        try:
            data = {}
            retries = 0
            precision = self.config.get("precision", 0.1)

            while retries < self.config.get("max_retry", 1):  # 最大重试次数为1
                try:
                    if not self.is_connected():
                        raise RuntimeError("串口未连接")

                    # 读取所有8个通道的数据(16个寄存器)
                    registers = self.modbus.read_holding_registers(
                        transmitter_cfg["id"],
                        transmitter_cfg["start_register"],
                        16  # 8通道×2寄存器/通道
                    )

                    if registers is None:
                        raise RuntimeError("没有读取到任何寄存器数据")

                    # 处理每个通道的值
                    for i in range(8):
                        idx = i * 2
                        if idx + 1 >= len(registers):
                            continue
                        raw_value = self.combine_registers_to_int(registers[idx], registers[idx + 1])
                        eng_value = raw_value * precision
                        data[i] = {
                            "raw_value": raw_value,
                            "eng_value": eng_value
                        }
                    self.last_success_time = time.monotonic()
                    return data
                except Exception as e:
                    retries += 1
                    self.logger.warning(
                        f"送变器 {transmitter_cfg['id']} 读取失败: {str(e)}, 尝试 {retries}/{self.config.get('max_retry', 1)}")
                    time.sleep(0.005 * retries)  # 缩短等待时间

            self.logger.error(f"送变器 {transmitter_cfg['id']} 读取失败，已达最大重试次数")
            return self.last_success_data.get(f"tx{transmitter_cfg['id']}",
                                              {i: {"raw_value": 0, "eng_value": 0.0} for i in range(8)})
        except Exception as e:
            self.logger.exception(f"处理送变器 {transmitter_cfg['id']} 数据时出错: {str(e)}")
            return self.last_success_data.get(f"tx{transmitter_cfg['id']}",
                                              {i: {"raw_value": 0, "eng_value": 0.0} for i in range(8)})

    def connect_serial(self):
        """连接串口设备"""
        try:
            # 关闭现有连接
            if self.modbus:
                self.modbus.close()

            # 创建新连接
            self.modbus = ModbusRTU(
                port=self.config.get("port"),
                baudrate=self.config.get("baudrate"),
                bytesize=self.config.get("bytesize"),
                parity=self.config.get("parity"),
                stopbits=self.config.get("stopbits"),
                timeout=self.config.get("timeout")
            )
            if self.modbus.is_connected():
                self.logger.info(f"已连接到串口 {self.config.get('port')}，波特率: {self.config.get('baudrate')}")
                return True
            else:
                self.logger.warning(f"串口连接失败: {self.config.get('port')}")
                return False
        except Exception as e:
            self.logger.error(f"串口连接异常: {str(e)}")
            return False

    def _run(self):
        """力传感器采集线程函数 (优化版)"""
        self.logger.info("力传感器采集线程启动")

        # 初始连接
        if not self.connect_serial():
            self.logger.error("初始连接失败")
            return

        while self.running:
            try:
                timestamp = time.monotonic() - GLOBAL_START_TIME

                # 为每个送变器读取数据
                force_data = {}
                for tx_cfg in self.config.get("transmitters", []):
                    tx_id = tx_cfg["id"]
                    tx_data = self.read_transmitter_data(tx_cfg)
                    if tx_data is not None:
                        force_data[f"tx{tx_id}"] = tx_data
                    else:
                        self.logger.warning(f"送变器 {tx_id} 数据读取失败")
                        # 使用最后成功数据
                        force_data[f"tx{tx_id}"] = self.last_success_data.get(f"tx{tx_id}",
                                                                              {i: {"raw_value": 0, "eng_value": 0.0} for
                                                                               i in range(8)})

                # 更新最新数据
                if force_data:
                    self.latest_data = {
                        "timestamp": timestamp,
                        "data": force_data
                    }

                # 自适应延迟控制
                elapsed = time.monotonic() - timestamp
                if elapsed < SYNC_INTERVAL:
                    time.sleep(SYNC_INTERVAL - elapsed)

            except serial.SerialException as e:
                self.logger.error(f"串口错误: {str(e)}")
                if self.modbus:
                    self.modbus.close()
                # 尝试重新连接
                if self.running:
                    self.connect_serial()
            except Exception as e:
                self.logger.error(f"力传感器采集异常: {str(e)}")
                time.sleep(0.005)

        # 清理资源
        if self.modbus:
            self.modbus.close()
            self.logger.info("力传感器串口已关闭")

    def start(self):
        """启动力传感器采集线程"""
        if self.running:
            self.logger.warning("力传感器已经在运行")
            return

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        """停止力传感器采集"""
        self.running = False

    def get_latest_data(self):
        """获取最新的力传感器数据"""
        return self.latest_data


# ================================ 足部压力传感器模块 ================================
class FootPressureSensor:
    """足部压力数据采集"""

    def __init__(self, port='COM14', baudrate=115200):
        self.port = port  # 串口号
        self.baudrate = baudrate  # 波特率
        self.ser = None  # 串口对象
        self.left_data = []  # 左脚压力数据
        self.right_data = []  # 右脚压力数据
        self.running = False  # 运行状态标志
        self.lock = threading.Lock()  # 线程锁
        self.latest_data = {
            "left": [0] * 18,
            "right": [0] * 18
        }  # 最新数据
        self.timestamp = 0  # 时间戳
        self.logger = logging.getLogger('FootPressure')

    def connect_serial(self):
        """连接串口设备"""
        try:
            # 创建串口连接对象
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.05  # 更短的读取超时时间
            )
            self.logger.info(f"成功连接到串口 {self.port}")
            return True
        except serial.SerialException as e:
            self.logger.error(f"连接失败: {e}")
            self.ser = None
            return False

    def get_one_data(self):
        """读取单个传感器数据点(两个字节)"""
        high_byte = int.from_bytes(self.ser.read(1), 'big')  # 读取高字节
        low_byte = int.from_bytes(self.ser.read(1), 'big')  # 读取低字节
        return (high_byte << 8) + low_byte  # 组合为16位整数

    def read_data(self):
        """持续读取串口数据的主循环"""
        self.running = True
        connection_retries = 0
        MAX_CONNECTION_RETRIES = 5  # 减少最大重连次数

        while self.running:
            # 检查或建立连接
            if not self.ser or not self.ser.is_open:
                if connection_retries < MAX_CONNECTION_RETRIES:
                    self.logger.info(f"尝试连接足部压力传感器 ({connection_retries + 1}/{MAX_CONNECTION_RETRIES})")
                    if self.connect_serial():
                        connection_retries = 0
                    else:
                        connection_retries += 1
                        time.sleep(0.5)  # 缩短等待时间
                        continue
                else:
                    self.logger.error("已达最大重连次数，停止尝试")
                    time.sleep(1)
                    continue

            try:
                # 寻找数据包起始字节 0xAA
                if self.ser.read(1) == b'\xAA':
                    value_total = 0xAA  # 初始化校验和累计值
                    packet_id = int.from_bytes(self.ser.read(1), 'big')  # 读取数据包ID
                    value_total += packet_id  # 累加到校验和

                    data_list = []
                    for _ in range(18):  # 读取18个传感器数据
                        value = self.get_one_data()
                        data_list.append(value)
                        # 将高低字节分别累加
                        value_total += (value >> 8) + (value & 0xFF)

                    checksum = int.from_bytes(self.ser.read(1), 'big')  # 读取校验和
                    # 验证校验和
                    if (value_total & 0xFF) == checksum:
                        with self.lock:
                            self.timestamp = time.monotonic() - GLOBAL_START_TIME
                            if packet_id == 0x01:
                                self.left_data = data_list
                                self.latest_data["left"] = data_list.copy()
                            elif packet_id == 0x02:
                                self.right_data = data_list
                                self.latest_data["right"] = data_list.copy()
                else:
                    # 如果不是起始字节，快速返回
                    pass
            except Exception as e:
                self.logger.error(f"读取错误: {e}")
                self.ser = None  # 断开连接，触发重连

        # 清理资源
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.logger.info("足部压力采集已停止")

    def get_latest_data(self):
        """获取最新数据"""
        with self.lock:
            return {
                "timestamp": self.timestamp,
                "left": self.left_data.copy(),
                "right": self.right_data.copy()
            }

    def start(self):
        """启动采集线程"""
        if self.running:
            self.logger.warning("已经在运行")
            return

        self.running = True
        self.thread = threading.Thread(target=self.read_data, daemon=True)
        self.thread.start()
        self.logger.info("足部压力采集已启动")

    def stop(self):
        """停止采集"""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


# ================================ Modbus模块 ================================
class ModbusRTU:
    """Modbus RTU通信实现"""

    def __init__(self, port, baudrate, bytesize, parity, stopbits, timeout):
        self.port = port
        self.baudrate = baudrate
        self.bytesize = bytesize
        self.parity = parity
        self.stopbits = stopbits
        self.timeout = timeout
        self.ser = None
        self.connect()

    def is_connected(self):
        """检查是否连接成功"""
        return self.ser and self.ser.is_open

    def connect(self):
        """连接串口"""
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=self.bytesize,
                parity=self.parity,
                stopbits=self.stopbits,
                timeout=self.timeout
            )
            logging.info(f"已连接到串口 {self.port}，波特率: {self.baudrate}")
            return True
        except Exception as e:
            logging.error(f"无法打开串口 {self.port}: {str(e)}")
            return False

    def close(self):
        """关闭串口连接"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            logging.info(f"串口 {self.port} 已关闭")

    def read_holding_registers(self, slave_address, start_register, num_registers):
        """
        读取保持寄存器
        参数:
            slave_address (int): 从站地址
            start_register (int): 起始寄存器地址
            num_registers (int): 读取寄存器数量
        返回:
            list: 读取到的寄存器值列表
        """
        if not self.is_connected():
            logging.warning("串口未连接")
            return None

        try:
            # 构建请求报文
            read_cmd = self._build_read_command(slave_address, 0x03, start_register, num_registers)

            # 发送请求
            self.ser.write(read_cmd)

            # 读取响应
            response = self._read_response(slave_address, 0x03, num_registers * 2)

            if response is None:
                logging.warning("读取响应超时")
                return None

            # 验证响应长度
            expected_length = 5 + num_registers * 2  # 从站地址(1)+功能码(1)+字节计数(1)+寄存器数据(2xN)+CRC(2)
            if len(response) < expected_length:
                logging.warning(f"响应长度不足: 期望 {expected_length} 字节, 实际 {len(response)} 字节")
                return None

            # 验证CRC
            if not self._verify_crc(response):
                logging.warning("CRC校验失败")
                return None

            # 解析响应数据
            data_bytes = response[3:-2]  # 去掉从站地址、功能码、字节计数和CRC

            # 将两个字节合并为一个16位寄存器值
            registers = []
            for i in range(0, len(data_bytes), 2):
                value = (data_bytes[i] << 8) | data_bytes[i + 1]
                registers.append(value)

            return registers

        except Exception as e:
            logging.error(f"读取保持寄存器出错: {str(e)}")
            return None

    def _build_read_command(self, slave_address, function_code, start_register, num_registers):
        """构建读取命令报文"""
        # 创建命令帧
        cmd = bytearray()
        cmd.append(slave_address)  # 从站地址
        cmd.append(function_code)  # 功能码 (0x03=读取保持寄存器)
        cmd.append((start_register >> 8) & 0xFF)  # 寄存器地址高8位
        cmd.append(start_register & 0xFF)  # 寄存器地址低8位
        cmd.append((num_registers >> 8) & 0xFF)  # 寄存器数量高8位
        cmd.append(num_registers & 0xFF)  # 寄存器数量低8位

        # 计算CRC16
        crc = self._calculate_crc(cmd)
        cmd.append(crc & 0xFF)  # CRC低8位
        cmd.append((crc >> 8) & 0xFF)  # CRC高8位

        return bytes(cmd)

    def _read_response(self, slave_address, function_code, num_bytes_expected):
        """
        读取响应数据
        返回完整的响应字节数组
        """
        # 等待响应
        time.sleep(0.005)  # 更短的等待时间

        # 读取响应头 (从站地址+功能码+字节计数) 至少3字节
        header = self.ser.read(3)

        if not header or len(header) < 3:
            return None

        # 验证从站地址
        if header[0] != slave_address:
            logging.warning(f"响应从站地址不匹配: 期望 {slave_address}, 收到 {header[0]}")
            return None

        # 验证功能码
        if header[1] != function_code:
            logging.warning(f"响应功能码不匹配: 期望 {function_code}, 收到 {header[1]}")
            return None

        # 获取数据字节数
        byte_count = header[2]
        expected_length = 5 + byte_count  # 3字节头 + 字节数 + 2字节CRC

        # 读取剩余数据
        remaining = self.ser.read(expected_length - 3)
        if not remaining:
            return None

        # 合并响应数据
        response = header + remaining

        return response

    def _calculate_crc(self, data):
        """计算Modbus CRC16校验码"""
        crc = 0xFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                if crc & 0x0001:
                    crc >>= 1
                    crc ^= 0xA001
                else:
                    crc >>= 1
        return crc

    def _verify_crc(self, data):
        """验证CRC校验码"""
        # 数据中包含CRC，整个帧的CRC应该为0
        crc = self._calculate_crc(data[:-2])
        return (crc & 0xFF) == data[-2] and ((crc >> 8) & 0xFF) == data[-1]


# ================================ 主系统 ================================
class MultiSensorSystem:
    """多传感器融合采集系统 (无IMU版)"""

    def __init__(self):
        """初始化系统"""
        # 创建输出文件夹
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(os.getcwd(), OUTPUT_DIR)  # 固定文件夹名
        self.deeplearning_dir = os.path.join(os.getcwd(), DEEPLEARNING_DIR)  # 深度学习数据文件夹
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.deeplearning_dir, exist_ok=True)

        # 数据文件路径
        self.csv_filename = os.path.join(self.output_dir, f"sensor_data_{timestamp}.csv")
        self.dl_csv_filename = os.path.join(self.deeplearning_dir, f"sensor_data_{timestamp}.csv")

        self.running = False
        self.writer_thread = None
        self.csv_file = None
        self.dl_csv_file = None
        self.csv_writer = None
        self.dl_csv_writer = None
        self.data_count = 0
        self.dl_data_count = 0
        self.start_time = time.monotonic()
        self.last_cycle_time = 0.0  # 记录上一次循环耗时

        # 初始化传感器 (仅保留力和足部压力传感器)
        self.force_reader = ForceSensorReader()
        self.foot_pressure = FootPressureSensor(port='COM14')

    def write_header(self):
        """生成CSV表头"""
        header = ['timestamp']

        # 力传感器表头
        for tx in self.force_reader.config["transmitters"]:
            tx_id = tx["id"]
            for ch in range(8):  # 每个送变器8个通道
                header.append(f'force_tx{tx_id}_ch{ch}')

        # 足部压力表头
        header += [f'foot_left_{i}' for i in range(1, 19)]
        header += [f'foot_right_{i}' for i in range(1, 19)]

        return header

    def write_dl_header(self):
        """生成深度学习数据CSV表头"""
        header = ['timestamp']

        # 选择力传感器通道：每个送变器取0,1,2,5,6,7通道
        for tx_id in [1, 2]:
            for ch in [0, 1, 2, 5, 6, 7]:
                header.append(f'force_tx{tx_id}_ch{ch}')

        # 足部压力表头
        header += [f'foot_left_{i}' for i in range(1, 19)]
        header += [f'foot_right_{i}' for i in range(1, 19)]

        return header

    def sample_writer(self):
        """数据写入线程"""
        try:
            # 创建主数据文件
            self.csv_file = open(self.csv_filename, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)

            # 创建深度学习数据文件
            self.dl_csv_file = open(self.dl_csv_filename, 'w', newline='')
            self.dl_csv_writer = csv.writer(self.dl_csv_file)

            # 写入表头
            header = self.write_header()
            self.csv_writer.writerow(header)

            dl_header = self.write_dl_header()
            self.dl_csv_writer.writerow(dl_header)

            self.csv_file.flush()
            self.dl_csv_file.flush()

            logger.info(f"主数据文件: {self.csv_filename}")
            logger.info(f"深度学习数据文件: {self.dl_csv_filename}")

            while self.running or not SAMPLE_QUEUE.empty():
                # 尝试从队列获取数据
                try:
                    sample = SAMPLE_QUEUE.get(timeout=0.5)
                except queue.Empty:
                    continue

                # 验证数据完整性
                if not self.validate_sample(sample):
                    logger.warning("无效数据样本，跳过写入")
                    continue

                # ===== 写入主数据文件 =====
                # 准备数据行
                timestamp = round(sample['timestamp'], 3)  # 时间戳保留三位小数
                row = [timestamp]

                # 力传感器数据
                for tx in self.force_reader.config["transmitters"]:
                    tx_id = tx["id"]
                    tx_key = f"tx{tx_id}"
                    tx_data = sample['force_data'].get(tx_key, {})
                    for ch in range(8):
                        ch_data = tx_data.get(ch, {})
                        eng_value = round(ch_data.get('eng_value', 0.0), 3)
                        row.append(eng_value)

                # 足部压力数据 (克转千克，保留三位小数)
                left_foot = [round(v / 1000.0, 3) for v in sample['foot_data']['left']]
                right_foot = [round(v / 1000.0, 3) for v in sample['foot_data']['right']]

                row.extend(left_foot)
                row.extend(right_foot)

                # 写入CSV
                self.csv_writer.writerow(row)
                self.data_count += 1

                # ===== 写入深度学习数据文件 =====
                dl_row = [timestamp]  # 时间戳保留三位小数

                # 选择指定的力传感器通道 (tx1和tx2的ch0,ch1,ch2,ch5,ch6,ch7)
                for tx_id in [1, 2]:
                    tx_key = f"tx{tx_id}"
                    tx_data = sample['force_data'].get(tx_key, {})
                    for ch in [0, 1, 2, 5, 6, 7]:
                        ch_data = tx_data.get(ch, {})
                        eng_value = round(ch_data.get('eng_value', 0.0), 3)
                        dl_row.append(eng_value)

                # 添加足部压力数据 (克转千克，保留三位小数)
                dl_row.extend(left_foot)
                dl_row.extend(right_foot)

                # 写入深度学习数据文件
                self.dl_csv_writer.writerow(dl_row)
                self.dl_data_count += 1

                # 定期刷新缓冲区
                if self.data_count % 50 == 0:  # 更频繁的刷新
                    self.csv_file.flush()
                    self.dl_csv_file.flush()

        except Exception as e:
            logger.error(f"数据写入异常: {str(e)}", exc_info=True)
        finally:
            if self.csv_file:
                self.csv_file.close()
            if self.dl_csv_file:
                self.dl_csv_file.close()
            logger.info(f"主数据文件写入完成，共写入 {self.data_count} 行数据")
            logger.info(f"深度学习数据文件写入完成，共写入 {self.dl_data_count} 行数据")

    def validate_sample(self, sample):
        """验证数据样本有效性"""
        if 'force_data' not in sample or 'foot_data' not in sample:
            return False

        # 检查时间戳合理性
        if sample['timestamp'] < 0 or sample['timestamp'] > (time.monotonic() - self.start_time + 10):
            return False

        return True

    def data_collection_loop(self):
        """主数据采集循环 (优化版)"""
        next_sample_time = time.monotonic()
        last_status_time = time.monotonic()
        last_stat_print = time.monotonic()
        stat_count = 0

        # 等待传感器初始化
        time.sleep(0.1)

        while self.running:
            try:
                current_time = time.monotonic()
                cycle_start = current_time
                stat_count += 1

                # 性能统计 (每秒输出一次)
                if current_time - last_stat_print >= 1.0:
                    fps = stat_count / (current_time - last_stat_print)
                    logger.info(
                        f"采集频率: {fps:.1f}Hz, 队列大小: {SAMPLE_QUEUE.qsize()}, 循环时间: {self.last_cycle_time * 1000:.1f}ms")
                    stat_count = 0
                    last_stat_print = current_time

                # 精确同步采集时刻
                if current_time < next_sample_time:
                    sleep_time = max(0, next_sample_time - current_time - 0.001)
                    if sleep_time > 0.001:
                        time.sleep(sleep_time)

                next_sample_time += SYNC_INTERVAL

                # 采集所有传感器数据
                sensor_data = {
                    "timestamp": time.monotonic() - GLOBAL_START_TIME
                }

                # 获取力传感器数据
                force_data = self.force_reader.get_latest_data()
                if force_data:
                    sensor_data["force_data"] = force_data.get("data", {})
                else:
                    sensor_data["force_data"] = self.create_default_force_data()

                # 获取足部压力数据
                sensor_data["foot_data"] = self.foot_pressure.get_latest_data()

                # 放入队列
                try:
                    SAMPLE_QUEUE.put(sensor_data, timeout=0.01)
                except queue.Full:
                    logger.warning("数据队列已满，丢弃新数据")

                # 记录循环时间
                self.last_cycle_time = time.monotonic() - cycle_start

            except Exception as e:
                logger.error(f"主采集循环异常: {str(e)}", exc_info=True)
                time.sleep(0.005)

    def create_default_force_data(self):
        """创建默认力传感器数据结构"""
        default_data = {}
        for tx in self.force_reader.config["transmitters"]:
            tx_id = tx["id"]
            default_data[f"tx{tx_id}"] = {i: {"raw_value": 0, "eng_value": 0.0} for i in range(8)}
        return default_data

    def start(self):
        """启动系统"""
        if self.running:
            return

        logger.info("===== 多传感器融合采集系统启动 (无IMU版) =====")
        logger.info(f"采集频率: {1 / SYNC_INTERVAL:.0f}Hz ({SYNC_INTERVAL * 1000:.0f}ms/次)")
        logger.info(f"主数据保存至: {os.path.abspath(self.output_dir)}")
        logger.info(f"深度学习数据保存至: {os.path.abspath(self.deeplearning_dir)}")

        # 启动传感器
        self.force_reader.start()
        self.foot_pressure.start()

        # 启动数据写入线程
        self.running = True
        self.writer_thread = threading.Thread(target=self.sample_writer, daemon=True)
        self.writer_thread.start()

        # 启动主采集循环
        self.collect_thread = threading.Thread(target=self.data_collection_loop, daemon=True)
        self.collect_thread.start()

        logger.info(f"系统启动完成")

    def stop(self):
        """停止系统"""
        if not self.running:
            return

        self.running = False
        logger.info("系统停止中...")

        # 等待采集线程结束
        if self.collect_thread.is_alive():
            self.collect_thread.join(timeout=2.0)

        # 停止传感器
        self.force_reader.stop()
        self.foot_pressure.stop()

        # 等待写入线程完成
        if self.writer_thread.is_alive():
            self.writer_thread.join(timeout=3.0)

        logger.info("系统已完全停止")


# 主程序入口
if __name__ == "__main__":
    # 创建并启动系统
    system = MultiSensorSystem()
    system.start()

    # 主循环
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n用户中断，系统停止中...")
        system.stop()

    print("程序结束")