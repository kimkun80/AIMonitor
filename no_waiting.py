import asyncio

import cv2
import numpy as np
import pyautogui
import time
import telegram
from telegram.error import TelegramError
import os
import threading
import json
from datetime import datetime

from PyQt6 import QtWidgets, QtCore
from PyQt6.QtGui import QIcon
from PyQt6.QtCore import pyqtSignal

worker_thread = None
stop_event = None
main_window = None

bot = None
def add_log(message: str):
    global main_window
    if main_window is not None:
        try:
            main_window.logRequested.emit(message)
            return
        except Exception:
            pass
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts} : {message}")

async def send_telegram_message(image_path, reason=""):
    # Config 기반으로 토큰/채널 사용
    _config = load_config()
    _token = _config.get('bot_token', '')
    _chat_id = _config.get('chat_id', '')

    if not _token or not _chat_id:
        add_log("Telegram token/chat_id not configured")
        return False

    _bot = telegram.Bot(token=_token)
    for _ in range(3):
        try:
            await _bot.send_photo(chat_id=_chat_id, photo=open(image_path, 'rb'))
            await _bot.send_message(chat_id=_chat_id, text=f"{get_com_name()} : {reason}")
            return True
        except TelegramError as e:
            add_log(f"Telegram error: {e}")
            await asyncio.sleep(2)
    return False

def is_similar(_file_name, _target_image, _screen_shot):
    _target_image = cv2.cvtColor(_target_image, cv2.COLOR_BGR2GRAY)
    _screen_shot = cv2.cvtColor(_screen_shot, cv2.COLOR_BGR2GRAY)

    best_score = -1.0
    best_scale = 1.0
    best_location = None

    # 멀티스케일 템플릿 매칭: 0.6x ~ 1.6x 범위에서 최적 스케일 탐색
    for scale in np.linspace(0.6, 1.6, 21):
        new_w = int(_target_image.shape[1] * scale)
        new_h = int(_target_image.shape[0] * scale)

        # 너무 작은/큰 스케일은 건너뜀
        if new_w < 5 or new_h < 5:
            continue
        if new_w > _screen_shot.shape[1] or new_h > _screen_shot.shape[0]:
            continue

        resized_target = cv2.resize(_target_image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

        res = cv2.matchTemplate(resized_target, _screen_shot, cv2.TM_CCOEFF_NORMED)
        score = float(np.max(res)) if res.size > 0 else -1.0

        if score > best_score:
            best_score = score
            best_scale = scale
            # 최고 점수의 위치 저장
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            best_location = max_loc

    _matching_rate = round(best_score, 2) * 100 if best_score >= 0 else 0

    # 설정에서 임계값을 읽어 비교
    try:
        _cfg = load_config()
        _threshold = int(_cfg.get('threshold', 75))
    except Exception:
        _threshold = 75

    add_log(f"{_file_name} : {_matching_rate}% (scale={round(best_scale, 2)}), TH : {_threshold}")

    is_matched = _matching_rate >= _threshold
    
    # 매칭된 경우 위치 정보 계산
    match_info = None
    if is_matched and best_location is not None:
        # 원본 스크린샷 크기에 맞춰 위치 조정
        new_w = int(_target_image.shape[1] * best_scale)
        new_h = int(_target_image.shape[0] * best_scale)
        
        x, y = best_location
        match_info = {
            'x': x,
            'y': y,
            'width': new_w,
            'height': new_h,
            'scale': best_scale,
            'score': _matching_rate
        }
    
    return is_matched, match_info

def draw_matching_box(screenshot, match_info):
    """
    스크린샷에 매칭된 위치에 빨간색 박스를 그립니다.
    """
    if match_info is None:
        return screenshot
    
    # 스크린샷 복사본 생성 (원본 변경 방지)
    result = screenshot.copy()
    
    x = match_info['x']
    y = match_info['y']
    width = match_info['width']
    height = match_info['height']
    
    # 빨간색 굵은 박스 그리기 (BGR 형식)
    cv2.rectangle(result, (x, y), (x + width, y + height), (0, 0, 255), 3)
    
    # 매칭 정보 텍스트 추가
    text = f"Match: {match_info['score']:.1f}%"
    cv2.putText(result, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return result

# 폴더의 모든 이미지 파일을 읽어들임
def load_target_images(folder_path):
    target_images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg"):
            image_path = os.path.join(folder_path, filename)
            image = cv2.imread(image_path)
            target_images.append([image, filename])
    return target_images

def load_config():
    # config.json 파일 읽기 (기본값 보장)
    with open('config.json', 'r') as file:
        config = json.load(file)

    if 'is_test_mode' not in config:
        config['is_test_mode'] = True
    if 'interval' not in config:
        config['interval'] = 5
    if 'threshold' not in config:
        config['threshold'] = 75
    if 'bot_token' not in config:
        config['bot_token'] = ""
    if 'chat_id' not in config:
        config['chat_id'] = ""
    if 'test_screenshot_path' not in config:
        config['test_screenshot_path'] = "img/screenshot/vampir_waiting_screenshot.png"

    return config

def save_config(config):
    with open('config.json', 'w') as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

def ensure_icon_ico():
    # icon.jpg -> icon.ico 변환 (가능 시 Pillow 사용)
    ico_path = 'icon.ico'
    jpg_path = 'icon.jpg'
    try:
        if not os.path.isfile(ico_path) and os.path.isfile(jpg_path):
            try:
                from PIL import Image
                with Image.open(jpg_path) as im:
                    # Windows 아이콘 표준 크기들 포함 (선택)
                    sizes = [(16,16), (32,32), (48,48), (64,64), (128,128), (256,256)]
                    im.save(ico_path, format='ICO', sizes=sizes)
            except Exception as e:
                # Pillow 없거나 실패 시 OpenCV로 256x256만 저장 시도
                try:
                    import cv2 as _cv
                    img = _cv.imread(jpg_path)
                    if img is not None:
                        resized = _cv.resize(img, (256,256), interpolation=_cv.INTER_AREA)
                        # OpenCV는 ICO 저장 미지원 → 실패
                except Exception:
                    pass
    except Exception:
        pass

def get_com_name():
    _config = load_config()
    return _config['com_name']


target_images = load_target_images('img/button')

print("김대리 기다리지 마 v250829")

async def notify_to_master(screenshot, reason = "", match_info = None):
    # 매칭된 위치에 박스 표시
    if match_info is not None:
        screenshot_with_box = draw_matching_box(screenshot, match_info)
    else:
        screenshot_with_box = screenshot
    
    screenshot_path = 'screenshot.png'
    cv2.imwrite(screenshot_path, screenshot_with_box)
    # 전송용 저해상도 이미지 생성 (가로/세로 절반)
    try:
        h, w = screenshot_with_box.shape[:2]
        resized = cv2.resize(screenshot_with_box, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        screenshot_small_path = 'screenshot_small.png'
        cv2.imwrite(screenshot_small_path, resized)
    except Exception as e:
        add_log(f"Failed to resize screenshot: {e}")
        screenshot_small_path = screenshot_path
    await send_telegram_message(screenshot_small_path, reason)


async def run_worker_async(_stop_event: threading.Event, _is_test_mode: bool, _interval_seconds: int):
    target_images = load_target_images('img/button')
    start_waiting = False
    used_test_screenshot = False
    is_stop_thread = False

    while not _stop_event.is_set():
        if _is_test_mode and not used_test_screenshot:
            # config에서 test screenshot 경로 읽어오기
            _config = load_config()
            test_screenshot_path = _config.get('test_screenshot_path', 'img/screenshot/vampir_waiting_screenshot.png')
            screenshot = cv2.imread(test_screenshot_path)
            used_test_screenshot = True
        else:
            screenshot = np.array(pyautogui.screenshot())

        # 현재 프레임에서의 매칭 여부 판단
        any_match = False
        matched_file_name = None
        matched_info = None
        for target_image in target_images:
            file_name = target_image[1]
            is_matched, match_info = is_similar(target_image[1], target_image[0], screenshot)
            if is_matched:
                any_match = True
                matched_file_name = file_name
                matched_info = match_info
                break

        if matched_file_name and matched_file_name.startswith('toggle_'):
            # 상태 전이 로직
            if not start_waiting and any_match:
                start_waiting = True
                add_log("Waiting started (first match detected)")
            elif start_waiting and not any_match:
                is_stop_thread = True
                # 매칭이 끊긴 시점 → 텔레그램 전송 후 종료
                add_log("Waiting ended(toggle). Sending notification and stopping...")
                reason = matched_file_name[len("toggle_"):]
                await notify_to_master(screenshot, reason, matched_info)
                # TODO : 필요한 경우, 자동 클릭 로직을 여기에 추가 가능
                if main_window is not None:
                    main_window.workerFinished.emit()
                break
        elif matched_file_name and matched_file_name.startswith('oneshot_'):
            is_stop_thread = True
            add_log("Waiting ended(oneshot). Sending notification and stopping...")
            reason = matched_file_name[len("oneshot_"):]
            await notify_to_master(screenshot, reason, matched_info)
            # TODO : 필요한 경우, 자동 클릭 로직을 여기에 추가 가능
            if main_window is not None:
                main_window.workerFinished.emit()
            break

        if not is_stop_thread:
            time.sleep(max(0, int(_interval_seconds)))


def worker_entry(_stop_event: threading.Event, _is_test_mode: bool, _interval_seconds: int):
    asyncio.run(run_worker_async(_stop_event, _is_test_mode, _interval_seconds))

class MainWindow(QtWidgets.QWidget):
    logRequested = pyqtSignal(str)
    workerFinished = pyqtSignal()  # 워커 종료 알림용 시그널 추가

    def __init__(self):
        super().__init__()
        self.setWindowTitle("김대리가 놀아서 만든 AI직원 v1.1")

        self.config = load_config()

        # 상태 표시 위젯 (Start/Stop 버튼 위에 배치)
        self.lbl_status = QtWidgets.QLabel("현재 상태: 대기 중")
        self.lbl_status.setStyleSheet("""
            QLabel {
                font-size: 14px;
                font-weight: bold;
                color: #333333;
                padding: 5px;
                background-color: #f0f0f0;
                border: 1px solid #cccccc;
                border-radius: 3px;
            }
        """)
        self.lbl_status.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        # 상단: 수평 레이아웃 (Start / Stop)
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setEnabled(False)

        top_layout = QtWidgets.QHBoxLayout()
        top_layout.addWidget(self.btn_start)
        top_layout.addWidget(self.btn_stop)

        # 하단: 수직 레이아웃 (설정 위젯들)
        self.chk_test_mode = QtWidgets.QCheckBox("Test Mode")
        self.chk_test_mode.setChecked(bool(self.config.get('is_test_mode', True)))

        # Threshold (dropdown) - Interval 위에 배치
        self.combo_threshold = QtWidgets.QComboBox()
        # 자주 쓰는 퍼센트 단계 제공
        threshold_values = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        for v in threshold_values:
            self.combo_threshold.addItem(f"{v}%", v)
        # config에서 초기값 설정 (기본 75)
        init_threshold = int(self.config.get('threshold', 75))
        if init_threshold not in threshold_values:
            # 목록에 없으면 동적으로 추가
            self.combo_threshold.addItem(f"{init_threshold}%", init_threshold)
        # 해당 값의 인덱스를 찾아 선택
        idx = max(0, self.combo_threshold.findData(init_threshold))
        self.combo_threshold.setCurrentIndex(idx)

        self.spin_interval = QtWidgets.QSpinBox()
        self.spin_interval.setRange(1, 3600)
        self.spin_interval.setValue(int(self.config.get('interval', 5)))
        self.spin_interval.setSuffix(" s")


        settings_layout = QtWidgets.QVBoxLayout()
        settings_layout.addWidget(self.chk_test_mode)

        threshold_row = QtWidgets.QHBoxLayout()
        threshold_row.addWidget(QtWidgets.QLabel("Threshold"))
        threshold_row.addWidget(self.combo_threshold, 1)
        settings_layout.addLayout(threshold_row)

        interval_row = QtWidgets.QHBoxLayout()
        interval_row.addWidget(QtWidgets.QLabel("Interval"))
        interval_row.addWidget(self.spin_interval, 1)
        settings_layout.addLayout(interval_row)

        # Telegram 설정: Bot Token
        token_row = QtWidgets.QHBoxLayout()
        token_row.addWidget(QtWidgets.QLabel("Telegram Bot Token"))
        self.edit_bot_token = QtWidgets.QLineEdit()
        self.edit_bot_token.setText(str(self.config.get('bot_token', '')))
        token_row.addWidget(self.edit_bot_token, 1)
        settings_layout.addLayout(token_row)

        # Telegram 설정: Chat ID
        chat_row = QtWidgets.QHBoxLayout()
        chat_row.addWidget(QtWidgets.QLabel("Chat ID"))
        self.edit_chat_id = QtWidgets.QLineEdit()
        self.edit_chat_id.setText(str(self.config.get('chat_id', '')))
        chat_row.addWidget(self.edit_chat_id, 1)
        settings_layout.addLayout(chat_row)

        # Test Screenshot Path
        test_screenshot_row = QtWidgets.QHBoxLayout()
        test_screenshot_row.addWidget(QtWidgets.QLabel("Test screen shot"))
        self.edit_test_screenshot_path = QtWidgets.QLineEdit()
        self.edit_test_screenshot_path.setText(str(self.config.get('test_screenshot_path', "img/screenshot/vampir_waiting_screenshot.png")))
        test_screenshot_row.addWidget(self.edit_test_screenshot_path, 1)
        self.btn_open_screenshot = QtWidgets.QPushButton("open")
        test_screenshot_row.addWidget(self.btn_open_screenshot)
        settings_layout.addLayout(test_screenshot_row)

        # # 가장 아래 Test 버튼
        # self.btn_test = QtWidgets.QPushButton("Test")
        # settings_layout.addWidget(self.btn_test)

        # 로그 뷰 (멀티라인)
        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMinimumHeight(120)
        settings_layout.addWidget(self.txt_log)

        # 메인 레이아웃
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.addWidget(self.lbl_status)  # 상태 표시 위젯 추가
        main_layout.addLayout(top_layout)
        main_layout.addLayout(settings_layout)
        self.setLayout(main_layout)

        # 시그널 연결
        self.btn_start.clicked.connect(self.on_start)
        self.btn_stop.clicked.connect(self.on_stop)
        self.chk_test_mode.toggled.connect(self.on_settings_changed)
        self.combo_threshold.currentIndexChanged.connect(self.on_settings_changed)
        self.spin_interval.valueChanged.connect(self.on_settings_changed)
        self.edit_bot_token.textChanged.connect(self.on_settings_changed)
        self.edit_chat_id.textChanged.connect(self.on_settings_changed)
        self.edit_test_screenshot_path.textChanged.connect(self.on_settings_changed)
        self.btn_open_screenshot.clicked.connect(self.on_open_screenshot)
        self.logRequested.connect(self.add_log)
        self.workerFinished.connect(self.on_stop)

        # 초기 상태 설정
        self.update_button_styles("idle")

    def update_button_styles(self, state):
        """버튼 배경색과 상태 텍스트를 업데이트합니다."""
        if state == "running":
            self.lbl_status.setText("현재 상태: 실행 중")
            self.lbl_status.setStyleSheet("""
                QLabel {
                    font-size: 14px;
                    font-weight: bold;
                    color: white;
                    padding: 5px;
                    background-color: #4CAF50;
                    border: 1px solid #45a049;
                    border-radius: 3px;
                }
            """)
            
        elif state == "stopped":
            self.lbl_status.setText("현재 상태: 중지됨")
            self.lbl_status.setStyleSheet("""
                QLabel {
                    font-size: 14px;
                    font-weight: bold;
                    color: white;
                    padding: 5px;
                    background-color: #f44336;
                    border: 1px solid #da190b;
                    border-radius: 3px;
                }
            """)
            
        else:  # "idle" - 초기 상태
            self.lbl_status.setText("현재 상태: 대기 중")
            self.lbl_status.setStyleSheet("""
                QLabel {
                    font-size: 14px;
                    font-weight: bold;
                    color: #333333;
                    padding: 5px;
                    background-color: #f0f0f0;
                    border: 1px solid #cccccc;
                    border-radius: 3px;
                }
            """)

    def on_settings_changed(self, *args):
        self.config['is_test_mode'] = self.chk_test_mode.isChecked()
        self.config['interval'] = int(self.spin_interval.value())
        try:
            self.config['threshold'] = int(self.combo_threshold.currentData())
        except Exception:
            self.config['threshold'] = 75
        if hasattr(self, 'edit_bot_token'):
            self.config['bot_token'] = self.edit_bot_token.text()
        if hasattr(self, 'edit_chat_id'):
            self.config['chat_id'] = self.edit_chat_id.text()
        if hasattr(self, 'edit_test_screenshot_path'):
            self.config['test_screenshot_path'] = self.edit_test_screenshot_path.text()
        save_config(self.config)

    def create_bot(self):
        return telegram.Bot(token=self.edit_bot_token.text())
    
    def on_start(self):
        self.add_log("\n\n* AI 직원 초기화 중 *")
        global worker_thread, stop_event
        if worker_thread is not None and worker_thread.is_alive():
            is_worker_died = False
            for _, idx in enumerate(range(10)):  # 최대 1초 대기 (0.1초 * 10번)
                self.add_log(f"Worker is still stopping... retrying({idx})")
                time.sleep(1)
                if not worker_thread.is_alive():
                    self.add_log(f"Worker has been died")
                    is_worker_died = True
                    break
            if not is_worker_died:
                self.add_log("Worker is still alived! stop the program")
                return

        self.add_log("\n\n* AI 직원 업무 시작 *")
        bot = self.create_bot()
        if bot is None:
            self.add_log("Telegram bot token is invalid")
            return
        else:
            self.add_log("Telegram bot created")


        self.on_settings_changed()

        stop_event = threading.Event()
        worker_thread = threading.Thread(
            target=worker_entry,
            args=(stop_event, self.config['is_test_mode'], int(self.config['interval'])),
            daemon=True,
        )
        self.add_log("Starting worker thread")
        worker_thread.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        
        # 버튼 스타일 업데이트
        self.update_button_styles("running")

    def on_stop(self):
        global worker_thread, stop_event
        if stop_event is not None:
            stop_event.set()

        if worker_thread is not None and worker_thread.is_alive():
            # UI가 멈추지 않도록 join은 짧게 시도
            worker_thread.join(timeout=0.1)

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        
        # 버튼 스타일 업데이트
        self.update_button_styles("stopped")
        self.add_log("Monitoring thread has been stopped")

    def on_open_screenshot(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select screenshot image",
            "./img",
            "Images (*.png *.jpg *.jpeg)"
        )
        if file_path:
            # 절대 경로로 변환
            abs_path = os.path.abspath(file_path)
            self.edit_test_screenshot_path.setText(abs_path)
            # config에 저장
            self.config['test_screenshot_path'] = abs_path
            save_config(self.config)

    def add_log(self, message: str):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.txt_log.appendPlainText(f"{now} : {message}")


def main():
    app = QtWidgets.QApplication([])
    global main_window
    ensure_icon_ico()
    if os.path.isfile('icon.ico'):
        app.setWindowIcon(QIcon('icon.ico'))
    main_window = MainWindow()
    main_window.resize(380, 180)
    if os.path.isfile('icon.ico'):
        main_window.setWindowIcon(QIcon('icon.ico'))
    main_window.show()
    app.exec()


if __name__ == "__main__":
    main()
