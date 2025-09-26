# cd src
# python -m utils.pyqt6.login

import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QHBoxLayout, QMessageBox, QTabWidget
)
from PyQt6.QtCore import Qt
from utils.pyqt6.auth_db import AuthDatabase

class SimpleLoginWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.db = AuthDatabase()
        self.initUI()
        self.center_window()

    def center_window(self):
        screen = QApplication.primaryScreen().availableGeometry()
        window_rect = self.frameGeometry()
        window_rect.moveCenter(screen.center())
        self.move(window_rect.topLeft())

    def initUI(self):
        self.setWindowTitle('身份认证')
        self.setFixedSize(320, 240)

        # 标签页
        self.tabs = QTabWidget()
        self.login_tab = self.create_login_tab()
        self.register_tab = self.create_register_tab()

        self.tabs.addTab(self.login_tab, "登录")
        self.tabs.addTab(self.register_tab, "注册")

        layout = QVBoxLayout()
        layout.addWidget(self.tabs)
        self.setLayout(layout)

    def create_login_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()

        # 控件
        self.username_login = QLineEdit()
        self.password_login = QLineEdit()
        self.password_login.setEchoMode(QLineEdit.EchoMode.Password)
        self.btn_login = QPushButton('登录')

        # 布局
        for text, edit in [("用户名:", self.username_login), ("密码:", self.password_login)]:
            hbox = QHBoxLayout()
            hbox.addWidget(QLabel(text))
            hbox.addWidget(edit)
            layout.addLayout(hbox)

        layout.addWidget(self.btn_login, alignment=Qt.AlignmentFlag.AlignCenter)

        widget.setLayout(layout)
        self.btn_login.clicked.connect(self.handle_login)
        self.password_login.returnPressed.connect(self.handle_login)

        return widget

    def create_register_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()

        self.username_reg = QLineEdit()
        self.password_reg = QLineEdit()
        self.password_reg.setEchoMode(QLineEdit.EchoMode.Password)
        self.confirm_reg = QLineEdit()
        self.confirm_reg.setEchoMode(QLineEdit.EchoMode.Password)
        self.btn_register = QPushButton('注册')

        for text, edit in [
            ("用户名:", self.username_reg),
            ("密码:", self.password_reg),
            ("确认密码:", self.confirm_reg)
        ]:
            hbox = QHBoxLayout()
            hbox.addWidget(QLabel(text))
            hbox.addWidget(edit)
            layout.addLayout(hbox)

        layout.addWidget(self.btn_register, alignment=Qt.AlignmentFlag.AlignCenter)

        widget.setLayout(layout)
        self.btn_register.clicked.connect(self.handle_register)

        return widget

    def handle_login(self):
        username = self.username_login.text().strip()
        password = self.password_login.text().strip()

        if not username or not password:
            QMessageBox.warning(self, '错误', '请输入完整信息！')
            return

        if self.db.authenticate_user(username, password):
            QMessageBox.information(self, '成功', f'欢迎，{username}!')
            self.accept_login()
        else:
            QMessageBox.warning(self, '失败', '用户名或密码错误！')
            self.password_login.clear()
            self.username_login.setFocus()

    def handle_register(self):
        username = self.username_reg.text().strip()
        password = self.password_reg.text().strip()
        confirm = self.confirm_reg.text().strip()

        if not username or not password or not confirm:
            QMessageBox.warning(self, '错误', '所有字段必填！')
            return

        if password != confirm:
            QMessageBox.warning(self, '错误', '两次密码不一致！')
            self.confirm_reg.clear()
            self.confirm_reg.setFocus()
            return

        if self.db.user_exists(username):
            QMessageBox.warning(self, '错误', '用户名已存在！')
            return

        if self.db.register_user(username, password):
            QMessageBox.information(self, '成功', '注册成功！请登录。')
            self.tabs.setCurrentIndex(0)
            self.clear_register_fields()
        else:
            QMessageBox.critical(self, '错误', '注册失败！')

    def clear_register_fields(self):
        self.username_reg.clear()
        self.password_reg.clear()
        self.confirm_reg.clear()

    def accept_login(self):
        from utils.pyqt6.mainui import MWindow
        self.main_window = MWindow()
        self.main_window.show()
        self.close()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = SimpleLoginWindow()
    window.show()
    sys.exit(app.exec())