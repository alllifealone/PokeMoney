from kivy.app import App
from kivy.lang import Builder
from kivy.uix.screenmanager import Screen
from kivy.clock import Clock
from kivy.uix.video import Video
import os

class SplashScreen(Screen):
    def on_enter(self):
        Clock.schedule_once(self.add_video, 0)  # 延迟到下一帧再访问 ids

    def add_video(self, *args):
        video_path = os.path.join(os.path.dirname(__file__), "logo.mp4")
        if not os.path.exists(video_path):
            print("❌ 找不到视频:", video_path)
            self.manager.current = "main"
            return

        vid = Video(source=video_path, state="play", options={"eos": "stop"})
        vid.size_hint = (1, 1)
        vid.fit_mode = "fill"
        self.ids.video_container.clear_widgets()
        self.ids.video_container.add_widget(vid)

        Clock.schedule_interval(lambda dt: self.check_end(vid), 0.1)

    def check_end(self, vid):
        if vid.duration > 0 and vid.position >= vid.duration:
            self.manager.current = "main"
            return False

class MainScreen(Screen):
    pass

class MyApp(App):
    def build(self):
        return Builder.load_file("test.kv")

if __name__ == "__main__":
    MyApp().run()