# =======================
#   全局窗口设定
# =======================
from kivy.config import Config
Config.set('graphics', 'width', '411')
Config.set('graphics', 'height', '731')

# =======================
#   必要 Imports
# =======================
import os
import csv
import random
import threading
from kivy.app import App
from kivy.lang import Builder
from kivy.clock import Clock
from kivy.properties import (
    StringProperty, ListProperty, NumericProperty
)
from kivy.uix.screenmanager import Screen, FadeTransition
from kivy.uix.video import Video
from kivy.metrics import dp
from kivy.factory import Factory
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.widget import Widget
from openai import OpenAI


# ============================================================
#  1) 启动页：SplashScreen —— 播放 logo 动画
# ============================================================
class SplashScreen(Screen):
    def on_enter(self):
        Clock.schedule_once(self._play_video, 0)

    def _play_video(self, dt):
        video_path = os.path.join(os.path.dirname(__file__), "logo2.mp4")
        if not os.path.exists(video_path):
            print("❌ 视频不存在，跳过播放:", video_path)
            self.manager.current = "main"
            return

        video = Video(source=video_path, state='play',
                      options={'eos': 'stop'})
        video.size_hint = (1, 1)
        video.fit_mode = "fill"
        video.bind(state=self._on_video_state)

        self.ids.video_container.clear_widgets()
        self.ids.video_container.add_widget(video)

    def _on_video_state(self, instance, value):
        if value == 'stop':
            self.manager.transition = FadeTransition(duration=0.8)
            self.manager.current = "main"


# ============================================================
#  2) 自选：WatchlistContent —— 加载 CSV，分页显示理财产品
# ============================================================
class WatchlistContent(Screen):
    recommend_text = StringProperty('')
    page_text = StringProperty('第1页')
    products = ListProperty([])
    page = NumericProperty(1)
    page_size = NumericProperty(8)
    total_pages = NumericProperty(1)

    def on_enter(self, *args):
        self.load_data()
        self.refresh_ui()

    # --- 加载 CSV 数据 ---
    def load_data(self):
        data_path = os.path.join(os.path.dirname(__file__), 'data.csv')
        items = []

        try:
            with open(data_path, encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader):

                    # 处理 BOM
                    if '\ufeffcode' in row:
                        row['code'] = row.pop('\ufeffcode')

                    items.append(row)

        except Exception as e:
            print("❌ 加载理财产品失败:", e)

        self.products = items
        self.total_pages = max(1, (len(items) + self.page_size - 1) // self.page_size)

        # 推荐产品
        if items:
            rec = random.choice(items)
            self.recommend_text = (
                f"推荐：{rec.get('name', '')}（{rec.get('code', '')}）\n"
                f"PE: {rec.get('PE', '')} 业绩: {rec.get('MRQ', '')}"
            )
        else:
            self.recommend_text = "暂无推荐产品"

    # --- 刷新 UI ---
    def refresh_ui(self):
        product_list = self.ids.product_list
        product_list.clear_widgets()
        self.page_text = f"第{self.page}页 / 共{self.total_pages}页"

        start = (self.page - 1) * self.page_size
        end = start + self.page_size

        for prod in self.products[start:end]:
            info = (
                f"{prod.get('name', '')}（{prod.get('code', '')}） | "
                f"PE: {prod.get('PE', '')} | 业绩: {prod.get('MRQ', '')}"
            )
            lbl = Label(
                text=info,
                font_size=15,
                color=(0.12, 0.12, 0.12, 1),
                size_hint_y=None,
                height=dp(32),
                halign='left',
                valign='middle'
            )
            lbl.bind(
                width=lambda inst, w: setattr(inst, 'text_size', (w, None))
            )
            product_list.add_widget(lbl)

    # --- 分页 ---
    def next_page(self):
        if self.page < self.total_pages:
            self.page += 1
            self.refresh_ui()

    def prev_page(self):
        if self.page > 1:
            self.page -= 1
            self.refresh_ui()

    # --- 兼容多种进入方式 ---
    def on_pre_enter(self, *args):
        self.load_data()
        self.refresh_ui()

    def on_kv_post(self, base_widget):
        self.load_data()
        self.refresh_ui()


# ============================================================
#  3) 资讯：NewsContent —— 加载 CSV，分页显示新闻
# ============================================================
class NewsContent(Screen):
    recommend_text = StringProperty('')
    page_text = StringProperty('第1页')
    news_list = ListProperty([])
    page = NumericProperty(1)
    page_size = NumericProperty(8)
    total_pages = NumericProperty(1)

    def on_enter(self, *args):
        self.load_data()
        self.refresh_ui()

    def load_data(self):
        data_path = os.path.join(os.path.dirname(__file__), 'news.csv')
        news_items = []

        try:
            with open(data_path, encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    title = row.get('新闻标题', '').strip()
                    if title:
                        news_items.append(row)
        except Exception as e:
            print("❌ 加载资讯失败:", e)

        self.news_list = news_items
        self.total_pages = max(1, (len(news_items) + self.page_size - 1) // self.page_size)

        if news_items:
            self.recommend_text = random.choice(news_items).get('新闻标题', '')
        else:
            self.recommend_text = "暂无推荐资讯"

    def refresh_ui(self):
        grid = self.ids.news_list
        grid.clear_widgets()
        self.page_text = f"第{self.page}页 / 共{self.total_pages}页"

        start = (self.page - 1) * self.page_size
        end = start + self.page_size

        for news in self.news_list[start:end]:
            card = BoxLayout(
                orientation='vertical',
                size_hint_y=None,
                height=dp(70),
                padding=[dp(12), dp(10)]
            )

            title_lbl = Label(
                text=news.get("新闻标题", ""),
                font_size=16,
                bold=True,
                color=(0.12, 0.16, 0.45, 1),
                size_hint_y=None,
                height=dp(40),
                halign='left',
                valign='middle'
            )
            title_lbl.bind(width=lambda inst, w: setattr(inst, 'text_size', (w, None)))
            card.add_widget(title_lbl)

            grid.add_widget(card)

    def next_page(self):
        if self.page < self.total_pages:
            self.page += 1
            self.refresh_ui()

    def prev_page(self):
        if self.page > 1:
            self.page -= 1
            self.refresh_ui()

    def on_pre_enter(self, *args):
        self.load_data()
        self.refresh_ui()

    def on_kv_post(self, base_widget):
        self.load_data()
        self.refresh_ui()


# ============================================================
#  4) 聊天页面：AIChatScreen —— 与 DeepSeek API 交互
# ============================================================
class AIChatScreen(Screen):

    def on_send_pressed(self):
        prompt = self.ids.user_input.text.strip()
        if not prompt:
            self.ids.status_label.text = "请输入消息"
            return

        self.add_message(prompt, role='user')
        self.ids.user_input.text = ''
        self.ids.status_label.text = "正在生成..."

        threading.Thread(
            target=self._request_thread,
            args=(prompt,),
            daemon=True
        ).start()

    def _request_thread(self, prompt):
        try:
            client = OpenAI(
                api_key="sk-fd15b4501c044017881bd6a070375bc0",
                base_url="https://api.deepseek.com"
            )
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": prompt}
                ]
            )
            content = response.choices[0].message.content
            Clock.schedule_once(lambda dt: self.on_response(content))
        except Exception as e:
            Clock.schedule_once(lambda dt: self.on_error(str(e)))

    def on_response(self, text):
        self.add_message(text, role='assistant')
        self.ids.status_label.text = ""

    def on_error(self, message):
        self.ids.status_label.text = f"错误: {message}"

    # --- 添加消息气泡 ---
    def add_message(self, text, role='assistant'):
        bubble_row = BoxLayout(
            orientation='horizontal',
            size_hint_y=None,
            height=dp(60)
        )

        # 内容 Label
        lbl = Label(
            text=text,
            size_hint_y=None,
            halign='left',
            valign='top',
            color=(1,1,1,1) if role == 'user' else (0.1,0.1,0.1,1),
            font_size=15,
            text_size=(self.width * 0.65, None)
        )
        lbl.texture_update()
        lbl.height = lbl.texture_size[1] + dp(18)

        # 圆角气泡
        bubble = BoxLayout(
            orientation='vertical',
            size_hint_x=0.7,
            padding=[dp(10), dp(8)]
        )
        from kivy.graphics import Color, RoundedRectangle

        with bubble.canvas.before:
            Color(rgba=(0.2, 0.45, 0.9, 1) if role == 'user' else (0.95, 0.95, 0.95, 1))
            rect = RoundedRectangle(size=bubble.size, pos=bubble.pos, radius=[dp(18)])

        bubble.bind(size=lambda inst, val: setattr(rect, 'size', val))
        bubble.bind(pos=lambda inst, val: setattr(rect, 'pos', val))
        bubble.add_widget(lbl)

        # 左/右对齐
        from kivy.uix.image import Image
        if role == 'user':
            bubble_row.add_widget(Widget(size_hint_x=0.1))
            bubble_row.add_widget(bubble)
            bubble_row.add_widget(Image(source='icons/logo.png', size_hint_x=0.13))
        else:
            bubble_row.add_widget(Image(source='icons/trade.png', size_hint_x=0.13))
            bubble_row.add_widget(bubble)
            bubble_row.add_widget(Widget(size_hint_x=0.1))

        self.ids.message_box.add_widget(bubble_row)

        Clock.schedule_once(lambda dt: self._scroll_bottom(), 0.05)

    def _scroll_bottom(self):
        self.ids.scroll.scroll_y = 0

    def clear_messages(self):
        self.ids.message_box.clear_widgets()
        self.ids.status_label.text = "会话已清空。"


# ============================================================
#  5) MainScreen —— 选项卡逻辑（Tab → Page）
# ============================================================
class MainScreen(Screen):
    selected_tab = StringProperty("持仓")

    def on_kv_post(self, base_widget):
        cm = self.ids.content_manager

        # 添加内容页面
        cm.add_widget(Factory.HomeContent())
        cm.add_widget(Factory.TradeContent())
        cm.add_widget(Factory.NewsContent())
        cm.add_widget(Factory.WealthContent())
        cm.add_widget(Factory.MineContent())
        cm.add_widget(Factory.WatchlistContent())

        cm.current = "home_content"

    def select_tab(self, tab):
        self.selected_tab = tab

        map_to_screen = {
            "持仓": "home_content",
            "自选": "watchlist_content",
            "AI管家": "trade_content",
            "资讯": "news_content",
            "理财": "wealth_content",
            "我的": "mine_content"
        }
        if tab in map_to_screen:
            self.ids.content_manager.current = map_to_screen[tab]


# ============================================================
#  App 主体
# ============================================================
class MyApp(App):
    def build(self):
        return Builder.load_file("app.kv")


if __name__ == "__main__":
    MyApp().run()
