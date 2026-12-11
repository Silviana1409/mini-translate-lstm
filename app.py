"""Mini Translate - aplikasi GUI terjemah EN<->ID berbasis LSTM."""
import threading, tkinter as tk
from tkinter import ttk

BLUE, DARK, BG, CARD = "#1E5BB8", "#14397A", "#F3F6FB", "#FFFFFF"
LANGS = ("English", "Indonesia")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mini Translate"); self.geometry("900x640"); self.minsize(760, 560)
        self.configure(bg=BG)
        self.tr = None
        self.build_ui()
        threading.Thread(target=self.boot, daemon=True).start()

    # ---------- UI ----------
    def build_ui(self):
        s = ttk.Style(self); s.theme_use("clam")
        s.configure("TCombobox", padding=6)
        s.configure("Accent.TButton", background=BLUE, foreground="white", font=("Segoe UI", 11, "bold"), padding=(18, 9), borderwidth=0)
        s.map("Accent.TButton", background=[("active", DARK), ("disabled", "#9DB6DE")])
        s.configure("Soft.TButton", background="#E3EAF6", foreground=DARK, font=("Segoe UI", 10), padding=(14, 9), borderwidth=0)
        s.map("Soft.TButton", background=[("active", "#CFDAEE")])

        head = tk.Frame(self, bg=BLUE); head.pack(fill="x")
        tk.Label(head, text="🌐  Mini Translate", bg=BLUE, fg="white", font=("Segoe UI", 20, "bold")).pack(side="left", padx=22, pady=16)
        self.badge = tk.Label(head, text="English ⇌ Indonesia", bg=BLUE, fg="#DCE8FA", font=("Segoe UI", 11))
        self.badge.pack(side="right", padx=22)

        bar = tk.Frame(self, bg=BG); bar.pack(fill="x", padx=22, pady=(16, 6))
        self.src = ttk.Combobox(bar, values=LANGS, state="readonly", width=14, font=("Segoe UI", 11)); self.src.set(LANGS[0])
        self.tgt = ttk.Combobox(bar, values=LANGS, state="readonly", width=14, font=("Segoe UI", 11)); self.tgt.set(LANGS[1])
        self.src.pack(side="left")
        ttk.Button(bar, text="⇄", width=4, style="Soft.TButton", command=self.swap).pack(side="left", padx=12)
        self.tgt.pack(side="left")
        self.src.bind("<<ComboboxSelected>>", lambda e: self.sync(self.src, self.tgt))
        self.tgt.bind("<<ComboboxSelected>>", lambda e: self.sync(self.tgt, self.src))
        self.count = tk.Label(bar, text="0 / 5000", bg=BG, fg="#6B7A99", font=("Segoe UI", 10, "bold")); self.count.pack(side="right")

        body = tk.Frame(self, bg=BG); body.pack(fill="both", expand=True, padx=22)
        self.inp = self.card(body, "TEKS ASAL", editable=True)
        row = tk.Frame(body, bg=BG); row.pack(pady=10)
        self.btn = ttk.Button(row, text="Terjemahkan  (Ctrl+Enter)", style="Accent.TButton", command=self.run); self.btn.pack(side="left", padx=5)
        ttk.Button(row, text="Bersihkan", style="Soft.TButton", command=self.clear).pack(side="left", padx=5)
        ttk.Button(row, text="Salin hasil", style="Soft.TButton", command=self.copy).pack(side="left", padx=5)
        self.out = self.card(body, "HASIL TERJEMAHAN", editable=False)

        self.status = tk.Label(self, text="Memuat model...", anchor="w", bg="#E3EAF6", fg=DARK, font=("Segoe UI", 9), padx=14, pady=5)
        self.status.pack(fill="x", side="bottom")
        self.inp.bind("<KeyRelease>", self.update_count)
        self.bind("<Control-Return>", lambda e: self.run())

    def card(self, parent, title, editable):
        f = tk.Frame(parent, bg=CARD, highlightbackground="#D5DDEB", highlightthickness=1); f.pack(fill="both", expand=True)
        tk.Label(f, text=title, bg=CARD, fg="#6B7A99", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(10, 0))
        t = tk.Text(f, wrap="word", font=("Segoe UI", 14), bd=0, bg=CARD, fg="#1B2540", padx=14, pady=8, height=5, undo=True)
        t.pack(fill="both", expand=True)
        if not editable:
            t.configure(state="disabled", fg=DARK)
        return t

    # ---------- logic ----------
    def direction(self):
        return "en-id" if self.src.get() == "English" else "id-en"

    def sync(self, a, b):
        b.set(LANGS[1] if a.get() == LANGS[0] else LANGS[0])
        self.badge.config(text=f"{self.src.get()} ⇌ {self.tgt.get()}")

    def swap(self):
        a, b = self.src.get(), self.tgt.get(); self.src.set(b); self.tgt.set(a)
        self.badge.config(text=f"{b} ⇌ {a}")

    def update_count(self, _=None):
        n = len(self.inp.get("1.0", "end-1c"))
        if n > 5000:
            self.inp.delete("1.0", "end"); self.inp.insert("1.0", self.inp.get("1.0", "end-1c")[:5000]); n = 5000
        self.count.config(text=f"{n} / 5000")

    def set_out(self, text):
        self.out.configure(state="normal"); self.out.delete("1.0", "end"); self.out.insert("1.0", text); self.out.configure(state="disabled")

    def clear(self):
        self.inp.delete("1.0", "end"); self.set_out(""); self.update_count()

    def copy(self):
        self.clipboard_clear(); self.clipboard_append(self.out.get("1.0", "end-1c")); self.status.config(text="Hasil disalin ke clipboard.")

    def boot(self):
        from translator import Translator
        self.tr = Translator()
        self.after(0, lambda: self.btn.state(["disabled"]))
        for d in ("en-id", "id-en"):
            if not self.tr.ready(d):
                self.after(0, lambda d=d: self.status.config(text=f"Pertama kali: melatih model LSTM {d} (±1-3 menit)..."))
                self.tr.train(d)
            self.tr.load(d)
        self.after(0, lambda: (self.btn.state(["!disabled"]), self.status.config(text="Siap. Model LSTM Seq2Seq (Encoder-Decoder) telah dimuat.")))

    def run(self):
        text = self.inp.get("1.0", "end-1c").strip()
        if not text or self.tr is None:
            return
        self.status.config(text="Menerjemahkan...")
        def job():
            lines = [self.tr.translate(l, self.direction()) if l.strip() else "" for l in text.split("\n")]
            self.after(0, lambda: (self.set_out("\n".join(lines)), self.status.config(text="Selesai.")))
        threading.Thread(target=job, daemon=True).start()


if __name__ == "__main__":
    App().mainloop()
