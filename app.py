"""MemeFace — накладає меми на обличчя у відео. Безкінечний генератор мемів + власні PNG."""
import os
import queue
import random
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import engine
import generator

MODE_LABELS = {
    "Авто (як задумано мемом)": "auto",
    "Все обличчя": "face",
    "Очі": "eyes",
    "Ніс": "nose",
    "Голова": "head",
}
IMG_EXT = (".png", ".webp", ".jpg", ".jpeg")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MemeFace — меми на обличчя")
        self.geometry("1020x760")
        self.minsize(900, 680)
        self.memes_dir = os.path.join(engine.app_dir(), "memes")
        os.makedirs(self.memes_dir, exist_ok=True)

        self.files = []
        self.src = None
        self.frame0 = None          # поточний кадр прев'ю (без мему)
        self.detector = None
        self.cancel = False
        self.q = queue.Queue()
        self.photo = None
        self.item = None            # поточний мем у прев'ю
        self._pending = None

        self._build()
        self.refresh_files()
        self.reroll()
        self.after(100, self.poll)

    # ---------------------------------------------------------------- UI
    def _build(self):
        left = ttk.Frame(self, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=10)
        right.pack(side="right", fill="both", expand=True)

        ttk.Button(left, text="1. Відкрити відео…", command=self.open_video).pack(fill="x")
        self.lbl_video = ttk.Label(left, text="Відео не вибрано", wraplength=300, foreground="#666")
        self.lbl_video.pack(fill="x", pady=(2, 8))

        ttk.Label(left, text="2. Звідки брати меми").pack(anchor="w")
        self.source = tk.StringVar(value="gen")
        ttk.Radiobutton(left, text="Генератор (безкінечно, випадкові)", variable=self.source, value="gen",
                        command=self.on_source).pack(anchor="w")
        ttk.Radiobutton(left, text="Один мій мем зі списку", variable=self.source, value="file",
                        command=self.on_source).pack(anchor="w")

        # --- групи генератора
        self.gbox = ttk.LabelFrame(left, text="Групи мемів (галочками)", padding=6)
        self.gbox.pack(fill="x", pady=6)
        self.gvars = {}
        for gid, (title, mode) in generator.GROUPS.items():
            v = tk.BooleanVar(value=True)
            self.gvars[gid] = v
            ttk.Checkbutton(self.gbox, text=title, variable=v, command=self.reroll).pack(anchor="w")
        self.gvars["mine"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.gbox, text="Мої PNG з папки memes", variable=self.gvars["mine"],
                        command=self.reroll).pack(anchor="w")
        r = ttk.Frame(self.gbox); r.pack(fill="x", pady=(4, 0))
        ttk.Button(r, text="Усі", width=6, command=lambda: self.set_all(True)).pack(side="left")
        ttk.Button(r, text="Жодної", width=8, command=lambda: self.set_all(False)).pack(side="left", padx=4)
        ttk.Button(r, text="🎲 Новий мем", command=self.reroll).pack(side="right")

        # --- список власних файлів
        self.fbox = ttk.LabelFrame(left, text="Мої меми (PNG)", padding=6)
        self.lst = tk.Listbox(self.fbox, height=6, exportselection=False)
        self.lst.pack(fill="x")
        self.lst.bind("<<ListboxSelect>>", lambda e: self.reroll())
        rr = ttk.Frame(self.fbox); rr.pack(fill="x", pady=4)
        ttk.Button(rr, text="Додати PNG…", command=self.add_meme).pack(side="left", expand=True, fill="x")
        ttk.Button(rr, text="Папка мемів", command=self.open_folder).pack(side="left", expand=True, fill="x", padx=(4, 0))

        # --- параметри
        opt = self.opt = ttk.LabelFrame(left, text="Параметри відео", padding=6)
        opt.pack(fill="x", pady=4)
        r1 = ttk.Frame(opt); r1.pack(fill="x")
        ttk.Label(r1, text="Змінювати мем кожні").pack(side="left")
        self.interval = tk.DoubleVar(value=0.0)
        ttk.Spinbox(r1, from_=0, to=60, increment=0.5, width=5, textvariable=self.interval).pack(side="left", padx=4)
        ttk.Label(r1, text="с (0 = не змінювати)").pack(side="left")
        self.per_face = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="Свій мем на кожне обличчя", variable=self.per_face).pack(anchor="w")

        r2 = ttk.Frame(opt); r2.pack(fill="x", pady=(4, 0))
        ttk.Label(r2, text="Куди ставити").pack(side="left")
        self.cmb_mode = ttk.Combobox(r2, values=list(MODE_LABELS), state="readonly", width=24)
        self.cmb_mode.current(0)
        self.cmb_mode.pack(side="left", padx=4)
        self.cmb_mode.bind("<<ComboboxSelected>>", lambda e: self.update_preview())

        ttk.Label(opt, text="Розмір, %").pack(anchor="w")
        self.scale = tk.IntVar(value=100)
        ttk.Scale(opt, from_=40, to=250, variable=self.scale, command=lambda v: self._sched_preview()).pack(fill="x")
        ttk.Label(opt, text="Згладжування руху, %").pack(anchor="w")
        self.smooth = tk.IntVar(value=45)
        ttk.Scale(opt, from_=0, to=90, variable=self.smooth).pack(fill="x")
        r3 = ttk.Frame(opt); r3.pack(fill="x", pady=(4, 0))
        ttk.Label(r3, text="Макс. облич у кадрі").pack(side="left")
        self.maxfaces = tk.IntVar(value=3)
        ttk.Spinbox(r3, from_=1, to=10, textvariable=self.maxfaces, width=4).pack(side="left", padx=4)

        self.btn_go = ttk.Button(left, text="3. Обробити й зберегти…", command=self.start)
        self.btn_go.pack(fill="x", pady=(8, 2))
        self.btn_stop = ttk.Button(left, text="Скасувати", command=self.stop, state="disabled")
        self.btn_stop.pack(fill="x")
        self.bar = ttk.Progressbar(left, mode="determinate")
        self.bar.pack(fill="x", pady=(6, 2))
        self.lbl_status = ttk.Label(left, text="", wraplength=300)
        self.lbl_status.pack(fill="x")

        # --- прев'ю
        self.canvas = tk.Canvas(right, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._sched_preview())
        self.seek = ttk.Scale(right, from_=0, to=1, command=lambda v: self._on_seek())
        self.seek.pack(fill="x", pady=(6, 0))
        self.lbl_item = ttk.Label(right, text="", foreground="#666")
        self.lbl_item.pack(anchor="w")
        ttk.Label(right, text="Прев'ю: рухайте повзунок, щоб перевірити розміщення; «🎲 Новий мем» — інший варіант",
                  foreground="#666").pack(anchor="w")
        self.on_source()

    def set_all(self, val):
        for g in generator.GROUPS:
            self.gvars[g].set(val)
        self.reroll()

    def on_source(self):
        if self.source.get() == "gen":
            self.fbox.pack_forget()
            self.gbox.pack(fill="x", pady=6, before=self.opt)
        else:
            self.gbox.pack_forget()
            self.fbox.pack(fill="x", pady=6, before=self.opt)
        self.reroll()

    # ---------------------------------------------------------------- мемі
    def refresh_files(self, select=None):
        self.lst.delete(0, "end")
        self.files = sorted(f for f in os.listdir(self.memes_dir) if f.lower().endswith(IMG_EXT))
        for f in self.files:
            self.lst.insert("end", f)
        if self.files:
            self.lst.selection_set(self.files.index(select) if select in self.files else 0)

    def add_meme(self):
        paths = filedialog.askopenfilenames(title="Виберіть мем (бажано PNG з прозорістю)",
                                            filetypes=[("Зображення", "*.png *.webp *.jpg *.jpeg")])
        last = None
        for p in paths:
            shutil.copyfile(p, os.path.join(self.memes_dir, os.path.basename(p)))
            last = os.path.basename(p)
        if last:
            self.refresh_files(last)
            self.reroll()

    def open_folder(self):
        try:
            os.startfile(self.memes_dir)           # Windows
        except AttributeError:
            messagebox.showinfo("Папка мемів", self.memes_dir)

    def all_files(self):
        return [os.path.join(self.memes_dir, f) for f in self.files]

    def selected_groups(self):
        return [g for g, v in self.gvars.items() if v.get()]

    def mode(self):
        return MODE_LABELS[self.cmb_mode.get()]

    def make_provider(self):
        """Повертає provider() для відео згідно з вибраним джерелом."""
        if self.source.get() == "file":
            sel = self.lst.curselection()
            if not sel:
                raise ValueError("Виберіть мем зі списку.")
            return engine.fixed_provider(engine.item_from_file(os.path.join(self.memes_dir, self.files[sel[0]])))
        groups = self.selected_groups()
        if "mine" in groups and not self.files:
            groups.remove("mine")
        if not groups:
            raise ValueError("Увімкніть хоча б одну групу мемів.")
        return engine.make_provider(groups, self.all_files(), seed=random.randrange(1 << 30))

    def reroll(self):
        try:
            self.item = self.make_provider()()
            self.lbl_item.config(text="Мем: " + self.item.name)
        except Exception as e:
            self.item = None
            self.lbl_item.config(text=str(e))
        self._sched_preview()

    # ---------------------------------------------------------------- відео
    def open_video(self):
        p = filedialog.askopenfilename(title="Виберіть відео",
                                       filetypes=[("Відео", "*.mp4 *.mov *.m4v *.avi *.mkv *.webm"), ("Усі файли", "*.*")])
        if not p:
            return
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok = cap.isOpened()
        cap.release()
        if not ok:
            messagebox.showerror("Помилка", "Не вдалося відкрити це відео.")
            return
        self.src = p
        self.lbl_video.config(text=os.path.basename(p), foreground="#000")
        self.seek.config(to=max(n - 1, 1))
        self.seek.set(n // 3)
        self._on_seek()

    def _on_seek(self):
        if not self.src:
            return
        self.frame0 = engine.read_frame(self.src, int(float(self.seek.get())))
        self._sched_preview()

    def get_detector(self):
        if self.detector is None:
            self.lbl_status.config(text="Завантаження моделі облич (лише 1-й раз)…")
            self.update_idletasks()
            self.detector = engine.MediaPipeDetector(max_faces=int(self.maxfaces.get()))
        return self.detector

    def _sched_preview(self):
        if self._pending:
            self.after_cancel(self._pending)
        self._pending = self.after(120, self.update_preview)

    def update_preview(self):
        self._pending = None
        if self.frame0 is None or self.item is None:
            return
        try:
            frame = engine.preview_frame(self.frame0, self.item, self.get_detector(),
                                         self.scale.get() / 100.0, self.mode())
        except Exception as e:
            self.lbl_status.config(text=f"Прев'ю: {e}")
            return
        self.lbl_status.config(text="")
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        h, w = frame.shape[:2]
        k = min(cw / w, ch / h)
        img = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (int(w * k), int(h * k))), cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo)

    # ---------------------------------------------------------------- обробка
    def start(self):
        if not self.src:
            return messagebox.showwarning("Увага", "Спочатку виберіть відео.")
        try:
            provider = self.make_provider()
        except Exception as e:
            return messagebox.showwarning("Увага", str(e))
        base = os.path.splitext(os.path.basename(self.src))[0]
        dst = filedialog.asksaveasfilename(title="Зберегти як", defaultextension=".mp4",
                                           initialfile=base + "_meme.mp4", filetypes=[("MP4", "*.mp4")])
        if not dst:
            return
        try:
            det = self.get_detector()
        except Exception as e:
            return messagebox.showerror("Помилка моделі",
                                        f"Не вдалося завантажити модель облич.\n{e}\n\n"
                                        "Перевірте інтернет або покладіть face_landmarker.task поруч із програмою.")
        self.cancel = False
        self.btn_go.config(state="disabled"); self.btn_stop.config(state="normal")
        kw = dict(scale=self.scale.get() / 100.0, smooth=self.smooth.get() / 100.0,
                  interval_s=float(self.interval.get()), per_face=self.per_face.get(),
                  mode_override=self.mode())
        threading.Thread(target=self.worker, args=(self.src, dst, provider, det, kw), daemon=True).start()

    def worker(self, src, dst, provider, det, kw):
        try:
            engine.process_video(src, dst, provider, det, **kw,
                                 on_progress=lambda i, n: self.q.put(("p", i, n)),
                                 should_cancel=lambda: self.cancel)
            self.q.put(("done", dst))
        except InterruptedError:
            self.q.put(("cancel",))
        except Exception as e:
            self.q.put(("err", str(e)))

    def stop(self):
        self.cancel = True

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "p":
                    i, n = m[1], m[2]
                    self.bar.config(maximum=max(n, 1), value=i)
                    self.lbl_status.config(text=f"Кадр {i} / {n}")
                else:
                    self.btn_go.config(state="normal"); self.btn_stop.config(state="disabled")
                    if m[0] == "done":
                        self.lbl_status.config(text="Готово: " + m[1])
                        messagebox.showinfo("Готово", "Відео збережено:\n" + m[1])
                    elif m[0] == "cancel":
                        self.lbl_status.config(text="Скасовано")
                    else:
                        self.lbl_status.config(text="Помилка")
                        messagebox.showerror("Помилка", m[1])
                    self.bar.config(value=0)
        except queue.Empty:
            pass
        self.after(100, self.poll)


if __name__ == "__main__":
    App().mainloop()
