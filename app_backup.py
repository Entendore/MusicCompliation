#!/usr/bin/env python3
"""
DJ Mix Studio Pro v3 — Numba-Accelerated Audio Analysis Engine
Install:  pip install PySide6 yt-dlp numpy numba
Requires: ffmpeg in PATH for analysis features
"""

import sys, os, subprocess, threading, json, math, re, base64, hashlib
import urllib.request, time, random
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
    QPushButton, QLabel, QLineEdit, QComboBox, QSlider, QProgressBar,
    QFileDialog, QGroupBox, QSplitter, QHeaderView, QMenu, QMessageBox,
    QSpinBox, QDoubleSpinBox, QCheckBox, QInputDialog, QStatusBar,
    QAbstractItemView, QSizePolicy, QScrollArea, QTextEdit, QFrame,
    QGridLayout, QToolButton
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl, QSize, QByteArray, QRectF
from PySide6.QtGui import (
    QIcon, QPixmap, QColor, QFont, QPainter, QPen, QBrush, QLinearGradient,
    QRadialGradient, QPainterPath, QPolygonF, QClipboard, QRegion
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

try:
    import numpy as np; HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# ═══════════════════════════════════════════════════════════════════
# NUMBA JIT-COMPILED DSP KERNELS
# ═══════════════════════════════════════════════════════════════════
if HAS_NUMBA and HAS_NUMPY:
    @nb.njit(fastmath=True, cache=True)
    def _numba_autocorr(odf, min_lag, max_lag):
        """JIT-compiled autocorrelation for BPM detection. ~100x faster than Python loop."""
        lags = max_lag - min_lag
        corr = np.zeros(lags, dtype=np.float64)
        for i in range(lags):
            lag = min_lag + i
            s = 0.0
            # Unrolled inner loop for performance
            for j in range(len(odf) - lag):
                s += odf[j] * odf[j + lag]
            corr[i] = s
        return corr

    @nb.njit(fastmath=True, cache=True)
    def _numba_peaks(samples, num_bars):
        """JIT-compiled waveform peak extraction."""
        peaks = np.zeros(num_bars, dtype=np.float64)
        n = len(samples)
        chunk = n // num_bars
        for i in range(num_bars):
            start = i * chunk
            end = start + chunk if i < num_bars - 1 else n
            mx = 0.0
            for j in range(start, end):
                v = samples[j]
                if v > mx: mx = v
                elif -v > mx: mx = -v
            peaks[i] = min(mx / 32768.0, 1.0)
        return peaks

    @nb.njit(fastmath=True, cache=True)
    def _numba_chroma(spec_2d, freqs, midi_map, n_frames, fft_sz, hop, frame_sz):
        """JIT-compiled chroma feature accumulation for key detection."""
        chroma = np.zeros(12, dtype=np.float64)
        for i in range(n_frames):
            for k in range(len(freqs)):
                if 65.0 <= freqs[k] <= 2000.0:
                    pc = midi_map[k]
                    if pc >= 0:
                        chroma[pc] += spec_2d[i, k] ** 2
        return chroma

    @nb.njit(fastmath=True, cache=True)
    def _numba_energy(samples):
        """JIT-compiled RMS energy calculation."""
        s = 0.0
        for i in range(len(samples)):
            s += samples[i] * samples[i]
        return math.sqrt(s / len(samples))

    # Warmup JIT compilation on import (runs once, takes ~1s)
    _dummy_odf = np.zeros(1000, dtype=np.float64)
    _dummy_s = np.zeros(1000, dtype=np.float32)
    _numba_autocorr(_dummy_odf, 10, 100)
    _numba_peaks(_dummy_s, 10)
    _numba_energy(_dummy_s)
    del _dummy_odf, _dummy_s

# ═══════════════════════════════════════════════════════════════════
# CONSTANTS & CAMELOT WHEEL
# ═══════════════════════════════════════════════════════════════════
HOME = Path.home()
APP_DIR = HOME / "DJMixStudio"
DOWNLOAD_DIR = APP_DIR / "Downloads"
MUSIC_DIR = APP_DIR / "Music"
COMPILATION_DIR = APP_DIR / "Compilations"
BG_CACHE_DIR = APP_DIR / "Backgrounds"
for _d in [APP_DIR, DOWNLOAD_DIR, MUSIC_DIR, COMPILATION_DIR, BG_CACHE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

MUSIC_EXTS = {'.mp3','.wav','.flac','.ogg','.m4a','.aac','.wma','.opus'}
VIDEO_EXTS = {'.mp4','.mkv','.webm','.avi','.mov'}
NOTE_NAMES = ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B']

CAMELOT = {1:('A♭m','B'),2:('E♭m','F♯/G♭'),3:('B♭m','D♭'),4:('Fm','A♭'),
    5:('Cm','E♭'),6:('Gm','B♭'),7:('Dm','F'),8:('Am','C'),9:('Em','G'),
    10:('Bm','D'),11:('F♯m','A'),12:('C♯m','E♭/D♯')}
CAMELOT_REV = {}
for _n,(_mi,_ma) in CAMELOT.items():
    CAMELOT_REV[_mi]=f"{_n}A"; CAMELOT_REV[_ma]=f"{_n}B"
    for orig, repl in [(_mi,_mi.replace('♭','b').replace('♯','#')),(_ma,_ma.replace('♭','b').replace('♯','#'))]:
        CAMELOT_REV[repl]=f"{_n}A" if 'm' in orig else f"{_n}B"
CAMELOT_COLORS = {}
for _i in range(12):
    _n=_i+1; _h=(_i*30)%360
    CAMELOT_COLORS[f"{_n}A"]=QColor.fromHsv(int(_h),200,160)
    CAMELOT_COLORS[f"{_n}B"]=QColor.fromHsv(int(_h),140,210)
TRANSITION_TYPES = {
    'perfect':("✦ Perfect Mix","Same key, similar BPM","#00ff88"),
    'harmonic':("↔ Harmonic","Compatible Camelot keys","#00d4ff"),
    'energy':("⚡ Energy Boost","Great energy jump","#ffaa00"),
    'bpm_change':("🔄 Tempo Shift","BPM change — beatmatch","#ff6bff"),
    'risky':("⚠ Risky","Key & BPM mismatch","#ff4757"),
    'unknown':("? Unknown","Analyze tracks first","#666688"),
}

# ═══════════════════════════════════════════════════════════════════
# BACKGROUND TRANSITION ENGINE
# ═══════════════════════════════════════════════════════════════════
BG_TRANSITIONS = [
    'None','Fade','Slide Left','Slide Right','Slide Up','Slide Down',
    'Wipe Left','Wipe Right','Wipe Up','Wipe Down',
    'Zoom In','Zoom Out','Dissolve','Circle Open','Circle Close',
    'Blinds H','Blinds V','Pixelate','Flash','Glitch'
]

class BackgroundTransitionWidget(QWidget):
    transition_finished = Signal()
    def __init__(self, parent=None):
        super().__init__(parent)
        self._cur_px=None; self._nxt_px=None; self._trans_type='Fade'
        self._duration=1500; self._progress=0.0; self._animating=False
        self._opacity=0.30; self._queue=[]
        self._scaled_cache={}; self._cache_size=QSize()
        self._dissolve_mask=[]; self._glitch_slices=[]
        self._timer=QTimer(self); self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick); self._t0=0
        self._auto_advance=False; self._auto_interval=8000
        self._auto_timer=QTimer(self); self._auto_timer.timeout.connect(self._auto_next)
        self._bg_playlist=[]; self._pl_index=-1; self._beat_sync=False; self._beat_bpm=128.0

    def set_background(self, px, trans_type=None):
        tt = trans_type or self._trans_type
        if self._animating: self._queue.append((px, tt))
        else: self._begin(px, tt)
    def set_transition(self, t): self._trans_type = t
    def set_duration(self, ms): self._duration = max(100, ms)
    def set_opacity(self, v): self._opacity = v; self.update()
    def start_slideshow(self, playlist, interval_ms=8000):
        self._bg_playlist=playlist; self._pl_index=-1
        self._auto_interval=interval_ms; self._auto_advance=True; self._auto_next()
    def stop_slideshow(self): self._auto_advance=False; self._auto_timer.stop()
    def enable_beat_sync(self, bpm): self._beat_sync=True; self._beat_bpm=max(60,min(bpm,200))
    def disable_beat_sync(self): self._beat_sync=False

    def _auto_next(self):
        if not self._bg_playlist: return
        self._pl_index=(self._pl_index+1)%len(self._bg_playlist)
        name,tt=self._bg_playlist[self._pl_index]
        px=BackgroundManager.get(name)
        if px:
            interval=int(60000/self._beat_bpm*32) if self._beat_sync else self._auto_interval
            self._auto_timer.start(interval); self.set_background(px,tt)

    def _begin(self, nxt, tt):
        self._nxt_px=nxt; self._trans_type=tt
        if not self._cur_px or tt=='None':
            self._cur_px=nxt; self._nxt_px=None; self.update(); return
        self._precompute(tt); self._animating=True; self._progress=0.0
        self._t0=time.monotonic()*1000; self._timer.start()

    def _precompute(self, tt):
        if tt=='Dissolve':
            random.seed(42); bs=24; cols=max(1,1920//bs); rows=max(1,1080//bs)
            self._dissolve_mask=[((r*73+c*137+r*c*31)%1000)/1000.0 for r in range(rows) for c in range(cols)]
        elif tt=='Glitch':
            random.seed(int(time.time()*1000)%99999)
            self._glitch_slices=[(random.randint(0,1080),random.randint(20,120),random.randint(-80,80)) for _ in range(30)]

    def _tick(self):
        elapsed=time.monotonic()*1000-self._t0
        raw=min(1.0,elapsed/self._duration)
        self._progress=raw*raw*(3-2*raw)
        if raw>=1.0: self._finish()
        self.update()

    def _finish(self):
        self._timer.stop(); self._cur_px=self._nxt_px
        self._nxt_px=None; self._animating=False; self._progress=0.0
        self.update(); self.transition_finished.emit()
        if self._queue:
            item=self._queue.pop(0)
            px,tt=(item,self._trans_type) if isinstance(item,QPixmap) else item
            self._begin(px,tt)

    def _scaled(self, px):
        key=id(px)
        if self._cache_size!=self.size() or key not in self._scaled_cache:
            self._scaled_cache.clear(); self._cache_size=self.size()
            self._scaled_cache[key]=px.scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.SmoothTransformation)
        return self._scaled_cache[key]

    def _draw(self, p, px, x_off=0, y_off=0, scale=1.0):
        if not px or px.isNull(): return
        sp=self._scaled(px)
        if scale!=1.0:
            nw,nh=int(sp.width()*scale),int(sp.height()*scale)
            sp=sp.scaled(nw,nh,Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.SmoothTransformation)
        x=(self.width()-sp.width())//2+int(x_off)
        y=(self.height()-sp.height())//2+int(y_off)
        p.drawPixmap(x,y,sp)

    def paintEvent(self, e):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(),QColor("#1a1a2e"))
        if not self._cur_px: p.end(); return
        if not self._animating or not self._nxt_px:
            p.setOpacity(self._opacity); self._draw(p,self._cur_px); p.end(); return
        t=self._progress
        fn=getattr(self,f'_t_{self._trans_type.lower().replace(" ","_")}',None)
        if fn: fn(p,t)
        else: self._t_fade(p,t)
        p.end()

    def _t_fade(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        p.setOpacity(self._opacity*t); self._draw(p,self._nxt_px)
    def _t_slide_left(self,p,t):
        w=self.width(); p.setOpacity(self._opacity)
        p.save(); p.translate(int(-t*w),0); self._draw(p,self._cur_px); p.restore()
        p.save(); p.translate(int((1-t)*w),0); self._draw(p,self._nxt_px); p.restore()
    def _t_slide_right(self,p,t):
        w=self.width(); p.setOpacity(self._opacity)
        p.save(); p.translate(int(t*w),0); self._draw(p,self._cur_px); p.restore()
        p.save(); p.translate(int(-(1-t)*w),0); self._draw(p,self._nxt_px); p.restore()
    def _t_slide_up(self,p,t):
        h=self.height(); p.setOpacity(self._opacity)
        p.save(); p.translate(0,int(-t*h)); self._draw(p,self._cur_px); p.restore()
        p.save(); p.translate(0,int((1-t)*h)); self._draw(p,self._nxt_px); p.restore()
    def _t_slide_down(self,p,t):
        h=self.height(); p.setOpacity(self._opacity)
        p.save(); p.translate(0,int(t*h)); self._draw(p,self._cur_px); p.restore()
        p.save(); p.translate(0,int(-(1-t)*h)); self._draw(p,self._nxt_px); p.restore()
    def _t_wipe_left(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        p.save(); p.setClipRect(0,0,int(t*self.width()),self.height()); p.setOpacity(self._opacity); self._draw(p,self._nxt_px); p.restore()
    def _t_wipe_right(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        w=self.width(); p.save(); p.setClipRect(int((1-t)*w),0,w,self.height()); p.setOpacity(self._opacity); self._draw(p,self._nxt_px); p.restore()
    def _t_wipe_up(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        p.save(); p.setClipRect(0,0,self.width(),int(t*self.height())); p.setOpacity(self._opacity); self._draw(p,self._nxt_px); p.restore()
    def _t_wipe_down(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        h=self.height(); p.save(); p.setClipRect(0,int((1-t)*h),self.width(),h); p.setOpacity(self._opacity); self._draw(p,self._nxt_px); p.restore()
    def _t_zoom_in(self,p,t):
        s=1.0+t*0.5; p.setOpacity(self._opacity*(1-t*0.8)); self._draw(p,self._cur_px,scale=s)
        p.setOpacity(self._opacity*t); self._draw(p,self._nxt_px)
    def _t_zoom_out(self,p,t):
        s=1.0-t*0.5; p.setOpacity(self._opacity*(1-t))
        if s>0.1: self._draw(p,self._cur_px,scale=s)
        p.setOpacity(self._opacity*t); self._draw(p,self._nxt_px,scale=1.0+(1-t)*0.3)
    def _t_dissolve(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        if not self._dissolve_mask: return
        bs=24; cols=max(1,self.width()//bs); p.setOpacity(self._opacity)
        for i,threshold in enumerate(self._dissolve_mask):
            r,c=divmod(i,cols)
            if threshold<t: p.save(); p.setClipRect(c*bs,r*bs,bs,bs); self._draw(p,self._nxt_px); p.restore()
    def _t_circle_open(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        max_r=math.hypot(self.width(),self.height())/2; r=int(t*max_r)
        path=QPainterPath(); path.addEllipse(QRectF(self.width()/2-r,self.height()/2-r,r*2,r*2))
        p.save(); p.setClipPath(path); p.setOpacity(self._opacity); self._draw(p,self._nxt_px); p.restore()
    def _t_circle_close(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._nxt_px)
        max_r=math.hypot(self.width(),self.height())/2; r=int((1-t)*max_r)
        if r>0:
            path=QPainterPath(); path.addEllipse(QRectF(self.width()/2-r,self.height()/2-r,r*2,r*2))
            p.save(); p.setClipPath(path); p.setOpacity(self._opacity); self._draw(p,self._cur_px); p.restore()
    def _t_blinds_h(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        n=10; bh=self.height()/n; p.setOpacity(self._opacity)
        for i in range(n): sh=int(bh*t)
            if sh>0: p.save(); p.setClipRect(0,int(i*bh),self.width(),sh); self._draw(p,self._nxt_px); p.restore()
    def _t_blinds_v(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        n=12; bw=self.width()/n; p.setOpacity(self._opacity)
        for i in range(n): sw=int(bw*t)
            if sw>0: p.save(); p.setClipRect(int(i*bw),0,sw,self.height()); self._draw(p,self._nxt_px); p.restore()
    def _t_pixelate(self,p,t):
        if t<0.5: block=int(2+t*2*50); p.setOpacity(self._opacity); self._draw_px(p,self._cur_px,block)
        else: block=int(50-(t-0.5)*2*50); p.setOpacity(self._opacity); self._draw_px(p,self._nxt_px,max(2,block))
    def _draw_px(self,p,px,block):
        if not px or px.isNull(): return
        if block<=2: self._draw(p,px); return
        sw,sh=max(1,px.width()//block),max(1,px.height()//block)
        small=px.scaled(sw,sh,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.FastTransformation)
        scaled=small.scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.FastTransformation)
        p.drawPixmap((self.width()-scaled.width())//2,(self.height()-scaled.height())//2,scaled)
    def _t_flash(self,p,t):
        if t<0.3:
            p.setOpacity(self._opacity); self._draw(p,self._cur_px)
            p.setOpacity(t/0.3*0.8); p.fillRect(self.rect(),QColor(255,255,255))
        elif t<0.7:
            p.setOpacity(self._opacity*0.3); p.fillRect(self.rect(),QColor(255,255,255))
            p.setOpacity(self._opacity); self._draw(p,self._nxt_px)
        else:
            p.setOpacity(self._opacity); self._draw(p,self._nxt_px)
            p.setOpacity((1-t)/0.3*0.5); p.fillRect(self.rect(),QColor(255,255,255))
    def _t_glitch(self,p,t):
        p.setOpacity(self._opacity); self._draw(p,self._cur_px)
        intensity=math.sin(t*math.pi); p.setOpacity(self._opacity)
        for y0,h,dx in self._glitch_slices:
            if random.random()>intensity: continue
            offset=int(dx*intensity*(1-t))
            src_y=int(y0*self.height()/1080); src_h=max(1,int(h*self.height()/1080))
            p.save(); p.setClipRect(0,src_y,self.width(),src_h); p.translate(offset,0); self._draw(p,self._nxt_px); p.restore()
        if intensity>0.3:
            p.setOpacity(intensity*0.15*self._opacity)
            p.save(); p.translate(-3,0); self._draw(p,self._nxt_px); p.restore()
            p.save(); p.translate(3,0); self._draw(p,self._nxt_px); p.restore()

# ═══════════════════════════════════════════════════════════════════
# NUMBA-ACCELERATED AUDIO ANALYSIS ENGINE
# ═══════════════════════════════════════════════════════════════════
class AudioAnalyzer:
    _cache: dict = {}
    @staticmethod
    def _run_ffmpeg(filepath, extra, timeout=30):
        cmd=['ffmpeg','-hide_banner','-nostats','-i',filepath]+extra+['-']
        try:
            r=subprocess.run(cmd,capture_output=True,timeout=timeout)
            return r.stdout if r.returncode==0 else None
        except Exception: return None

    @staticmethod
    def get_duration(filepath):
        try:
            r=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration',
                '-of','default=noprint_wrappers=1:nokey=1',filepath],capture_output=True,text=True,timeout=10)
            if r.returncode==0: return float(r.stdout.strip())
        except Exception: pass
        return 0

    @staticmethod
    def compute_waveform(filepath, num_bars=80):
        raw=AudioAnalyzer._run_ffmpeg(filepath,['-ac','1','-ar','11025','-f','s16le','-acodec','pcm_s16le'],20)
        if not raw: return []
        try:
            samples=np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if len(samples) < num_bars * 2: return []
            limit = min(len(samples), 2000000)
            samples = samples[:limit]
            if HAS_NUMBA:
                return _numba_peaks(samples, num_bars).tolist()
            else:
                chunk=len(samples)//num_bars; peaks=[]
                for i in range(num_bars):
                    s,e=i*chunk,min((i+1)*chunk,len(samples))
                    peaks.append(min(float(np.max(np.abs(samples[s:e])))/32768.0, 1.0))
                return peaks
        except Exception: return []

    @staticmethod
    def detect_bpm(filepath):
        if not HAS_NUMPY: return None
        h=hashlib.md5(filepath.encode()).hexdigest()
        if h in AudioAnalyzer._cache and 'bpm' in AudioAnalyzer._cache[h]:
            return AudioAnalyzer._cache[h]['bpm']
        raw=AudioAnalyzer._run_ffmpeg(filepath,['-ac','1','-ar','22050','-f','f32le','-acodec','pcm_f32le'],30)
        if not raw: return None
        try:
            samples=np.frombuffer(raw,dtype=np.float32)
            if len(samples)<22050: return None
            samples=samples[:len(samples)//4*4]
            fs=22050; frame_sz=int(fs*0.02); n_frames=len(samples)//frame_sz
            if n_frames<50: return None
            samples=samples[:n_frames*frame_sz].reshape(n_frames,frame_sz)
            energy=np.sum(samples**2,axis=1); odf=np.diff(energy); odf=np.maximum(odf,0)
            min_lag=max(1,int(fs*60/200/frame_sz)); max_lag=min(len(odf)//2,int(fs*60/50/frame_sz))
            if max_lag<=min_lag: return None

            # --- NUMBA ACCELERATED AUTOCORRELATION ---
            if HAS_NUMBA:
                corr = _numba_autocorr(odf.astype(np.float64), min_lag, max_lag)
            else:
                # Pure numpy fallback (still vectorized, but memory heavy for large arrays)
                corr = np.array([np.dot(odf[:len(odf)-l], odf[l:]) for l in range(min_lag, max_lag)])

            if len(corr)==0: return None
            pk=np.argmax(corr)+min_lag; bpm=60.0/(pk*frame_sz/fs)
            if 60<=bpm<=200: bpm=round(bpm,1)
            elif 30<=bpm<60: bpm=round(bpm*2,1)
            elif 200<bpm<=400: bpm=round(bpm/2,1)
            else: bpm=None
            if h not in AudioAnalyzer._cache: AudioAnalyzer._cache[h]={}
            AudioAnalyzer._cache[h]['bpm']=bpm; return bpm
        except Exception: return None

    @staticmethod
    def detect_key(filepath):
        if not HAS_NUMPY: return None
        h=hashlib.md5(filepath.encode()).hexdigest()
        if h in AudioAnalyzer._cache and 'key' in AudioAnalyzer._cache[h]:
            return AudioAnalyzer._cache[h]['key']
        raw=AudioAnalyzer._run_ffmpeg(filepath,['-ac','1','-ar','22050','-f','f32le','-acodec','pcm_f32le','-t','30'],30)
        if not raw: return None
        try:
            samples=np.frombuffer(raw,dtype=np.float32)
            if len(samples)<44100: return None
            s,e=len(samples)//6,5*len(samples)//6; samples=samples[s:e]
            fft_sz,hop=8192,4096; cnt=0
            # Precompute frequency array and midi mapping
            freqs=np.fft.rfftfreq(fft_sz,1/22050)
            mask=(freqs>=65)&(freqs<=2000)
            midi_map=np.full(len(freqs), -1, dtype=np.int32)
            for k in np.where(mask)[0]:
                midi_map[k] = int(round(69 + 12*np.log2(freqs[k]/440.0))) % 12

            n_frames=(len(samples)-fft_sz)//hop
            if n_frames < 10: return None

            # --- NUMBA ACCELERATED CHROMA ---
            if HAS_NUMBA and HAS_NUMBA:
                spec_2d = np.zeros((n_frames, len(freqs)), dtype=np.float32)
                for i in range(n_frames):
                    w = samples[i*hop : i*hop+fft_sz] * np.hanning(fft_sz)
                    spec_2d[i] = np.abs(np.fft.rfft(w))
                chroma = _numba_chroma(spec_2d, freqs, midi_map, n_frames, fft_sz, hop, 0)
            else:
                chroma=np.zeros(12); 
                for i in range(n_frames):
                    w=samples[i*hop:i*hop+fft_sz]*np.hanning(fft_sz)
                    spec=np.abs(np.fft.rfft(w)); m=mask
                    pc=np.round(69+12*np.log2(freqs[m]/440.0)).astype(int)%12
                    energy=spec[m]**2
                    for p2,ene in zip(pc,energy): chroma[p2]+=ene
                    cnt+=1

            if not HAS_NUMBA: chroma/=cnt
            profiles={'major':np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]),
                'minor':np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])}
            best_c,best_k=-999,'C Major'
            for mode,prof in profiles.items():
                pr=prof
                for sh in range(12):
                    c=float(np.corrcoef(np.roll(chroma,-sh),pr)[0,1])
                    if c>best_c: best_c=c; best_k=f"{NOTE_NAMES[sh]} {'Major' if mode=='major' else 'Minor'}"
            result={'key':best_k,'camelot':CAMELOT_REV.get(best_k),'chroma':chroma.tolist(),'confidence':round(best_c,2)}
            if h not in AudioAnalyzer._cache: AudioAnalyzer._cache[h]={}
            AudioAnalyzer._cache[h]['key']=result; return result
        except Exception: return None

    @staticmethod
    def compute_energy(filepath):
        raw=AudioAnalyzer._run_ffmpeg(filepath,['-ac','1','-ar','11025','-f','f32le','-acodec','pcm_f32le'],20)
        if not raw: return 0.5
        try:
            samples=np.frombuffer(raw,dtype=np.float32)[:500000]
            if HAS_NUMBA:
                return float(min(1.0, _numba_energy(samples) * 10))
            else:
                return float(min(1.0, np.sqrt(np.mean(samples**2)) * 10))
        except Exception: return 0.5

# ═══════════════════════════════════════════════════════════════════
# BACKGROUND IMAGE MANAGER
# ═══════════════════════════════════════════════════════════════════
class BackgroundManager:
    _images: dict = {}; _sources: dict = {}; _thumbnails: dict = {}
    @staticmethod
    def add_from_file(filepath):
        px=QPixmap(str(filepath))
        if px.isNull(): return None
        name=Path(filepath).stem
        thumb=px.scaled(160,100,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
        BackgroundManager._images[name]=px; BackgroundManager._sources[name]='file'
        BackgroundManager._thumbnails[name]=thumb; return name
    @staticmethod
    def add_from_data_uri(data_uri):
        m=re.match(r'data:(image/[\w+]+);base64,(.+)',data_uri.strip())
        if not m: return None
        try:
            img_data=base64.b64decode(m.group(2)); px=QPixmap(); px.loadFromData(img_data)
            if px.isNull(): return None
            name=f"data_uri_{len(BackgroundManager._images)}"
            thumb=px.scaled(160,100,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            BackgroundManager._images[name]=px; BackgroundManager._sources[name]='data_uri'
            BackgroundManager._thumbnails[name]=thumb; return name
        except Exception: return None
    @staticmethod
    def add_from_url(url):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            resp=urllib.request.urlopen(req,timeout=10); data=resp.read()
            px=QPixmap(); px.loadFromData(data)
            if px.isNull(): return None
            name=f"url_{len(BackgroundManager._images)}"
            thumb=px.scaled(160,100,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            BackgroundManager._images[name]=px; BackgroundManager._sources[name]='url'
            BackgroundManager._thumbnails[name]=thumb; return name
        except Exception: return None
    @staticmethod
    def add_from_clipboard(clipboard):
        px=clipboard.pixmap()
        if px and not px.isNull():
            name=f"clip_{len(BackgroundManager._images)}"
            thumb=px.scaled(160,100,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            BackgroundManager._images[name]=px; BackgroundManager._sources[name]='clipboard'
            BackgroundManager._thumbnails[name]=thumb; return name
        img=clipboard.image()
        if img and not img.isNull():
            name=f"clip_{len(BackgroundManager._images)}"; px=QPixmap.fromImage(img)
            thumb=px.scaled(160,100,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            BackgroundManager._images[name]=px; BackgroundManager._sources[name]='clipboard'
            BackgroundManager._thumbnails[name]=thumb; return name
        text=clipboard.text()
        if text and text.strip().startswith('data:'): return BackgroundManager.add_from_data_uri(text.strip())
        return None
    @staticmethod
    def get(name): return BackgroundManager._images.get(name)
    @staticmethod
    def thumbnail(name): return BackgroundManager._thumbnails.get(name)
    @staticmethod
    def names(): return list(BackgroundManager._images.keys())
    @staticmethod
    def remove(name):
        BackgroundManager._images.pop(name,None); BackgroundManager._sources.pop(name,None)
        BackgroundManager._thumbnails.pop(name,None)

# ═══════════════════════════════════════════════════════════════════
# CUSTOM WIDGETS
# ═══════════════════════════════════════════════════════════════════
class WaveformBar(QWidget):
    def __init__(self,color="#00d4ff",num_bars=60,h=28,parent=None):
        super().__init__(parent); self.peaks=[]; self.color=QColor(color)
        self.n=num_bars; self.setFixedHeight(h); self.playhead=-1.0
    def set_peaks(self,p): self.peaks=p; self.update()
    def set_playhead(self,p): self.playhead=p; self.update()
    def paintEvent(self,e):
        if not self.peaks: return
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w,h=self.width(),self.height(); n=min(len(self.peaks),self.n)
        if n==0: p.end(); return
        bw=max(1,(w-n)//n+1); gap=1; tw=n*(bw+gap); xo=max(0,(w-tw)//2)
        for i in range(n):
            idx=int(i*len(self.peaks)/n); pk=self.peaks[idx]
            bh=max(1,int(pk*h*0.85)); x=xo+i*(bw+gap); y=(h-bh)//2
            c=QColor(self.color); c.setAlpha(160+int(pk*95))
            grad=QLinearGradient(x,y,x,y+bh)
            grad.setColorAt(0,c); grad.setColorAt(1,QColor(c.red()//2,c.green()//2,c.blue()//2,c.alpha()))
            p.fillRect(x,y,bw,bh,grad)
        if 0<=self.playhead<=1:
            p.setPen(QPen(QColor(255,255,255,200),2))
            p.drawLine(int(self.playhead*w),0,int(self.playhead*w),h)
        p.end()

class CamelotWheelWidget(QWidget):
    key_clicked=Signal(str)
    def __init__(self,highlight=None,parent=None):
        super().__init__(parent); self.highlight=highlight or set()
        self.setFixedSize(180,180); self.setMouseTracking(True)
    def set_highlight(self,h): self.highlight=h; self.update()
    def paintEvent(self,e):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx,cy=self.width()//2,self.height()//2; r_out,r_in=80,40; p.translate(cx,cy)
        for i in range(12):
            num=i+1; a_s=math.radians(i*30-90-15); a_e=math.radians(i*30-90+15)
            for j,mode in enumerate(['A','B']):
                r1,r2=(r_in,r_out) if j==0 else (0,r_in)
                if r1==0:
                    p.setBrush(CAMELOT_COLORS[f"{num}{mode}"]); p.setPen(Qt.PenStyle.NoPen)
                    p.drawEllipse(QPointF(0,0),r2,r2); continue
                path=QPainterPath(); path.moveTo(r1*math.cos(a_s),r1*math.sin(a_s))
                path.arcTo(-r1,-r1,2*r1,2*r1,int(-a_s*180/math.pi),int((a_s-a_e)*180/math.pi))
                path.lineTo(r2*math.cos(a_e),r2*math.sin(a_e))
                path.arcTo(-r2,-r2,2*r2,2*r2,int(-a_e*180/math.pi),int((a_e-a_s)*180/math.pi))
                path.closeSubpath(); label=f"{num}{mode}"; c=CAMELOT_COLORS.get(label,QColor(100,100,100))
                if label in self.highlight: c=c.lighter(160); p.setPen(QPen(QColor("#ffffff"),2))
                else: p.setPen(QPen(QColor(40,40,80),1))
                p.setBrush(c); p.drawPath(path)
                mid_a=(a_s+a_e)/2; mid_r=(r1+r2)/2; p.setPen(QColor(0,0,0))
                f=p.font(); f.setPointSize(6); f.setBold(True); p.setFont(f)
                p.drawText(QPointF(mid_r*math.cos(mid_a)-7,mid_r*math.sin(mid_a)+4),label)
        p.end()
    def mousePressEvent(self,e):
        cx,cy=self.width()//2,self.height()//2; dx,dy=e.x()-cx,e.y()-cy
        dist=math.sqrt(dx*dx+dy*dy); ang=math.degrees(math.atan2(dy,dx))+90
        if ang<0: ang+=360
        num=int((ang+15)/30)%12+1; mode='B' if dist<40 else 'A'
        self.key_clicked.emit(f"{num}{mode}")

class EnergyCurveWidget(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent); self.points=[]; self.setFixedHeight(70)
    def set_points(self,pts): self.points=pts; self.update()
    def paintEvent(self,e):
        if len(self.points)<2: return
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w,h=self.width(),self.height(); pad=8; pw,ph=w-2*pad,h-2*pad
        path=QPainterPath(); path.moveTo(pad,h-pad)
        for i,(energy,label) in enumerate(self.points):
            x=pad+i*pw/(len(self.points)-1); y=h-pad-energy*ph; path.lineTo(x,y)
        path.lineTo(pad+pw,h-pad); path.closeSubpath()
        grad=QLinearGradient(0,pad,0,h-pad)
        grad.setColorAt(0,QColor(0,212,255,80)); grad.setColorAt(1,QColor(0,212,255,10))
        p.setBrush(grad); p.setPen(Qt.PenStyle.NoPen); p.drawPath(path)
        p.setPen(QPen(QColor("#00d4ff"),2)); path2=QPainterPath()
        for i,(energy,label) in enumerate(self.points):
            x=pad+i*pw/(len(self.points)-1); y=h-pad-energy*ph
            if i==0: path2.moveTo(x,y); else: path2.lineTo(x,y)
        p.drawPath(path2)
        for i,(energy,label) in enumerate(self.points):
            x=pad+i*pw/(len(self.points)-1); y=h-pad-energy*ph
            p.setBrush(QColor("#00d4ff")); p.setPen(QPen(QColor("#fff"),1))
            p.drawEllipse(QPointF(x,y),3,3)
            if label and len(self.points)<=20:
                p.setPen(QColor("#888")); f=p.font(); f.setPointSize(7); p.setFont(f)
                p.drawText(int(x)-18,int(y)-7,label[:14])
        p.end()

class TrackCard(QWidget):
    remove_requested=Signal(object); add_requested=Signal(object)
    def __init__(self,track_data,mode='library',parent=None):
        super().__init__(parent); self.track=track_data; self.mode=mode; self._build(); self.setFixedHeight(58)
    def _build(self):
        lo=QHBoxLayout(self); lo.setContentsMargins(6,3,6,3); lo.setSpacing(8)
        t=self.track; cam=t.get('camelot') or '?'
        c=CAMELOT_COLORS.get(cam,QColor(80,80,120))
        self.key_lbl=QLabel(cam)
        self.key_lbl.setStyleSheet(f"background:{c.name()};color:#000;font-weight:bold;font-size:10px;"
            f"border-radius:4px;min-width:30px;max-width:38px;padding:2px 3px;")
        self.key_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter); lo.addWidget(self.key_lbl)
        info=QVBoxLayout(); info.setSpacing(1)
        title=t.get('title','?')
        if len(title)>40: title=title[:37]+"…"
        self.title_lbl=QLabel(f"<b>{title}</b>")
        self.title_lbl.setStyleSheet("font-size:11px;color:#e0e0e0;"); info.addWidget(self.title_lbl)
        sub=t.get('artist',''); bpm=t.get('bpm')
        if bpm: sub+=f"  •  {bpm:.0f} BPM" if isinstance(bpm,(int,float)) else f"  •  {bpm}"
        key=t.get('key')
        if key: sub+=f"  •  {key}"
        self.sub_lbl=QLabel(sub); self.sub_lbl.setStyleSheet("font-size:9px;color:#8888aa;"); info.addWidget(self.sub_lbl)
        lo.addLayout(info,1)
        self.wave=WaveformBar(color=c.name(),num_bars=35,h=22)
        if t.get('peaks'): self.wave.set_peaks(t['peaks'])
        lo.addWidget(self.wave,2)
        energy=t.get('energy',0.5); ec=QColor.fromHsv(int((1-energy)*120),200,200)
        eb=QFrame(); eb.setFixedWidth(5); eb.setFixedHeight(36)
        eb.setStyleSheet(f"background:{ec.name()};border-radius:2px;"); lo.addWidget(eb)
        if self.mode=='available':
            btn=QPushButton("➕"); btn.setFixedSize(26,26)
            btn.setStyleSheet("background:#2d5e3e;color:#00ff88;border:none;border-radius:4px;font-size:13px;")
            btn.clicked.connect(lambda: self.add_requested.emit(self.track)); lo.addWidget(btn)
        elif self.mode=='compilation':
            btn=QPushButton("✕"); btn.setFixedSize(26,26)
            btn.setStyleSheet("background:#5e2d2d;color:#ff4757;border:none;border-radius:4px;font-size:13px;")
            btn.clicked.connect(lambda: self.remove_requested.emit(self.track)); lo.addWidget(btn)
    def update_data(self,t):
        self.track.update(t)
        if t.get('peaks'): self.wave.set_peaks(t['peaks'])
        cam=t.get('camelot') or '?'; c=CAMELOT_COLORS.get(cam,QColor(80,80,120))
        self.key_lbl.setText(cam)
        self.key_lbl.setStyleSheet(f"background:{c.name()};color:#000;font-weight:bold;font-size:10px;"
            f"border-radius:4px;min-width:30px;max-width:38px;padding:2px 3px;")

# ═══════════════════════════════════════════════════════════════════
# MIX ANALYSIS
# ═══════════════════════════════════════════════════════════════════
def analyze_transition(t1,t2):
    bpm1,bpm2=t1.get('bpm'),t2.get('bpm')
    cam1,cam2=t1.get('camelot'),t2.get('camelot')
    e1,e2=t1.get('energy',0.5),t2.get('energy',0.5)
    score=0; ttype='unknown'; details=[]; key_score=0
    if cam1 and cam2 and cam1!='?' and cam2!='?':
        n1,m1=int(cam1[:-1]),cam1[-1]; n2,m2=int(cam2[:-1]),cam2[-1]
        if n1==n2: key_score=100; details.append("Same key — perfect harmonic")
        elif abs(n1-n2) in (1,11): key_score=80; details.append("Adjacent keys — harmonic")
        elif m1!=m2 and n1==n2: key_score=60; details.append("Relative major/minor")
        else: key_score=20; details.append("Distant keys — use FX")
    else: key_score=50; details.append("Key unknown")
    bpm_score=50; bpm_ratio=1.0
    if bpm1 and bpm2:
        bpm_ratio=max(bpm1,bpm2)/max(min(bpm1,bpm2),1)
        if bpm_ratio<=1.03: bpm_score=100; details.append("BPM matched")
        elif bpm_ratio<=1.08: bpm_score=80; details.append("BPM close")
        elif bpm_ratio<=1.20: bpm_score=50; details.append(f"BPM ratio {bpm_ratio:.2f}")
        else: bpm_score=20; details.append(f"Large BPM diff {bpm_ratio:.2f}")
    energy_diff=e2-e1
    if 0<=energy_diff<=0.15: e_score=90; details.append("Gradual energy rise ✓")
    elif -0.1<=energy_diff<0: e_score=70; details.append("Slight energy drop")
    elif 0.15<energy_diff<=0.3: e_score=60; details.append("Energy jump — exciting")
    elif energy_diff>0.3: e_score=30; details.append("Big energy jump — risky")
    else: e_score=40; details.append("Energy drop — use as break")
    score=int(key_score*0.4+bpm_score*0.3+e_score*0.3)
    if key_score>=100 and bpm_score>=80: ttype='perfect'
    elif key_score>=80: ttype='harmonic'
    elif e_score>=60 and energy_diff>0.15: ttype='energy'
    elif bpm_score<=50 and key_score<=50: ttype='risky'
    elif bpm_score<=80: ttype='bpm_change'
    else: ttype='harmonic'
    cf_seconds=3.0
    if bpm1 and bpm2:
        cf_beats=32 if score>=70 else 16
        cf_seconds=max(1.5,min(cf_beats/max(bpm1,1)*60,30))
    name,desc,color=TRANSITION_TYPES[ttype]
    return {'type':ttype,'name':name,'desc':desc,'color':color,'score':score,'details':details,
        'bpm_ratio':bpm_ratio,'cf_seconds':round(cf_seconds,1),'key_score':key_score,
        'bpm_score':bpm_score,'energy_score':e_score}

def smart_auto_mix(tracks):
    if len(tracks)<3: return tracks[:]
    scored=[(i,t.get('energy',0.5),t.get('camelot'),t) for i,t in enumerate(tracks)]
    scored.sort(key=lambda x:x[1]); mid=len(scored)//3
    ordered=[scored[mid]]; pool=scored[:mid][::-1]+scored[mid+1:]
    while pool:
        last=ordered[-1]; bi,bs=0,-999
        for j,(idx,e,cam,t) in enumerate(pool):
            s=0; ed=abs(e-last[1])
            s+=(1-ed)*40 if e>last[1] else (1-ed)*20
            if cam and last[2] and cam!='?' and last[2]!='?':
                n1,n2=int(last[2][:-1]),int(cam[:-1])
                if n1==n2: s+=30
                elif abs(n1-n2) in (1,11): s+=20
                elif abs(n1-n2) in (2,10): s+=10
            if s>bs: bs=s; bi=j
        ordered.append(pool.pop(bi))
    return [o[3] for o in ordered]

# ═══════════════════════════════════════════════════════════════════
# TABS (Library, Downloads, Compilation, Player, Backgrounds)
# ═══════════════════════════════════════════════════════════════════
class LibraryWidget(QWidget):
    tracks_selected=Signal(list)
    def __init__(self,parent=None): super().__init__(parent); self.all_tracks=[]; self._build()
    def _build(self):
        lo=QVBoxLayout(self); lo.setContentsMargins(8,8,8,8)
        row=QHBoxLayout()
        self.path_edit=QLineEdit(str(MUSIC_DIR))
        self.path_edit.setPlaceholderText("Folder to scan…")
        bb=QPushButton("📁"); bb.setFixedWidth(36); bb.clicked.connect(self._browse)
        bs=QPushButton("🔍 Scan"); bs.clicked.connect(self._scan)
        ba=QPushButton("⚡ Analyze"); ba.setStyleSheet("background:#6c5ce7;color:white;border:none;border-radius:6px;")
        ba.clicked.connect(self._analyze_all)
        row.addWidget(QLabel("Folder:")); row.addWidget(self.path_edit,1)
        row.addWidget(bb); row.addWidget(bs); row.addWidget(ba); lo.addLayout(row)
        fr=QHBoxLayout()
        self.search=QLineEdit(); self.search.setPlaceholderText("🔍 Search…")
        self.search.textChanged.connect(self._filter); fr.addWidget(self.search)
        fr.addWidget(QLabel("BPM:"))
        self.bpm_min=QSpinBox(); self.bpm_min.setRange(0,300); self.bpm_min.setPrefix("≥")
        self.bpm_min.valueChanged.connect(self._filter); fr.addWidget(self.bpm_min)
        self.bpm_max=QSpinBox(); self.bpm_max.setRange(0,300); self.bpm_max.setPrefix("≤")
        self.bpm_max.valueChanged.connect(self._filter); fr.addWidget(self.bpm_max)
        fr.addWidget(QLabel("Key:"))
        self.key_filter=QComboBox(); self.key_filter.addItem("All")
        for i in range(1,13):
            self.key_filter.addItem(f"{i}A ({CAMELOT[i][0]})")
            self.key_filter.addItem(f"{i}B ({CAMELOT[i][1]})")
        self.key_filter.currentTextChanged.connect(self._filter); fr.addWidget(self.key_filter)
        fr.addStretch(); lo.addLayout(fr)
        self.scroll=QScrollArea(); self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.container=QWidget(); self.card_layout=QVBoxLayout(self.container)
        self.card_layout.setSpacing(2); self.card_layout.setContentsMargins(0,0,0,0)
        self.card_layout.addStretch(); self.scroll.setWidget(self.container)
        lo.addWidget(self.scroll,1)
        bot=QHBoxLayout(); self.cnt=QLabel("0 tracks")
        ba2=QPushButton("➕ Add Selected"); ba2.setObjectName("addCompBtn"); ba2.clicked.connect(self._add_sel)
        bot.addWidget(self.cnt); bot.addStretch(); bot.addWidget(ba2); lo.addLayout(bot)
    def _browse(self):
        d=QFileDialog.getExistingDirectory(self,"Folder",self.path_edit.text())
        if d: self.path_edit.setText(d)
    def _scan(self):
        d=self.path_edit.text()
        if not os.path.isdir(d): QMessageBox.warning(self,"Error","Not a folder"); return
        self.all_tracks=[]
        for p in sorted(Path(d).rglob("*")):
            if p.suffix.lower() in MUSIC_EXTS:
                n=p.stem; a,t2=("",n) if " - " not in n else n.split(" - ",1)
                self.all_tracks.append({'filepath':str(p),'title':t2.strip(),'artist':a.strip(),
                    'bpm':None,'key':None,'camelot':None,'energy':0.5,'peaks':[]})
        self._filter()
    def _filter(self):
        txt=self.search.text().lower(); bmin,bmax=self.bpm_min.value(),self.bpm_max.value()
        kf=self.key_filter.currentText()
        while self.card_layout.count():
            it=self.card_layout.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        filtered=[]
        for t in self.all_tracks:
            if txt and txt not in t['title'].lower() and txt not in t['artist'].lower(): continue
            bpm=t.get('bpm')
            if bpm:
                if bmin and bpm<bmin: continue
                if bmax and bpm>bmax: continue
            if kf!="All":
                cam=t.get('camelot') or ''
                if not kf.startswith(cam[:2]): continue
            filtered.append(t)
        for t in filtered:
            c=TrackCard(t,'library'); c.add_requested.connect(lambda tr: self.tracks_selected.emit([tr]))
            self.card_layout.addWidget(c)
        self.card_layout.addStretch()
        self.cnt.setText(f"{len(filtered)}/{len(self.all_tracks)}")
    def _analyze_all(self):
        def worker():
            total=len(self.all_tracks); done=0
            for t in self.all_tracks:
                fp=t['filepath']
                if not t.get('bpm'): t['bpm']=AudioAnalyzer.detect_bpm(fp)
                if not t.get('key'):
                    kd=AudioAnalyzer.detect_key(fp)
                    if kd: t['key']=kd['key']; t['camelot']=kd['camelot']
                if t.get('energy')==0.5: t['energy']=AudioAnalyzer.compute_energy(fp)
                if not t.get('peaks'): t['peaks']=AudioAnalyzer.compute_waveform(fp)
                done+=1
            QTimer.singleShot(0,self._filter)
        threading.Thread(target=worker,daemon=True).start()
    def _add_sel(self):
        fps=[w.track for i in range(self.card_layout.count()) if isinstance(w:=self.card_layout.itemAt(i).widget(),TrackCard)]
        if fps: self.tracks_selected.emit(fps)

class DownloadThread(QThread):
    progress=Signal(int,str); finished=Signal(bool,str); info_ready=Signal(dict)
    def __init__(self,url,dl_type="audio",quality="best",output_dir=None):
        super().__init__(); self.url=url; self.dl_type=dl_type
        self.quality=quality; self.output_dir=output_dir or str(DOWNLOAD_DIR); self._stop=False
    def cancel(self): self._stop=True
    def run(self):
        try:
            self.progress.emit(0,"Fetching info…")
            r=subprocess.run(["yt-dlp","--dump-json","--no-download",self.url],capture_output=True,text=True,timeout=30)
            if r.returncode!=0: self.finished.emit(False,f"Error: {r.stderr[:300]}"); return
            info=json.loads(r.stdout); self.info_ready.emit(info)
            if self._stop: self.finished.emit(False,"Cancelled"); return
            os.makedirs(self.output_dir,exist_ok=True)
            tmpl=os.path.join(self.output_dir,"%(title)s.%(ext)s")
            cmd=["yt-dlp","--newline","--progress"]
            if self.dl_type=="audio":
                cmd+=["-x","--audio-format","mp3","--audio-quality","0" if self.quality=="best" else "5"]
            else:
                qmap={"best":"bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                      "medium":"bestvideo[height<=720]+bestaudio/best[height<=720]",
                      "low":"bestvideo[height<=480]+bestaudio/best[height<=480]"}
                cmd+=["-f",qmap.get(self.quality,qmap["best"])]
            cmd+=["-o",tmpl,self.url]; self.progress.emit(10,"Downloading…")
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            filepath=None
            for line in proc.stdout:
                if self._stop: proc.terminate(); self.finished.emit(False,"Cancelled"); return
                line=line.strip(); m=re.search(r"(\d+(?:\.\d+)?)%",line)
                if m: self.progress.emit(int(min(float(m.group(1)),99)),f"Downloading {float(m.group(1)):.0f}%")
                if "Destination:" in line: filepath=line.split("Destination:")[-1].strip()
            proc.wait()
            if proc.returncode==0:
                if not filepath:
                    safe=re.sub(r'[<>:"/\\|?*]','',info.get("title","?"))
                    for ext in (MUSIC_EXTS if self.dl_type=="audio" else VIDEO_EXTS):
                        p=os.path.join(self.output_dir,safe+ext)
                        if os.path.exists(p): filepath=p; break
                self.progress.emit(100,"Done!"); self.finished.emit(True,filepath or "Done")
            else: self.finished.emit(False,f"Exit code {proc.returncode}")
        except FileNotFoundError: self.finished.emit(False,"yt-dlp not found!\npip install yt-dlp")
        except Exception as e: self.finished.emit(False,str(e))

class DownloadWidget(QWidget):
    download_complete=Signal(str)
    def __init__(self,parent=None): super().__init__(parent); self._thread=None; self._build()
    def _build(self):
        lo=QVBoxLayout(self); lo.setContentsMargins(8,8,8,8)
        g1=QGroupBox("📥 Download"); v1=QVBoxLayout(g1)
        self.url=QLineEdit(); self.url.setPlaceholderText("Paste URL…"); self.url.returnPressed.connect(self._start)
        v1.addWidget(self.url)
        r1=QHBoxLayout(); r1.addWidget(QLabel("Type:"))
        self.type_cb=QComboBox(); self.type_cb.addItems(["🎵 Audio","🎬 Video"]); r1.addWidget(self.type_cb)
        r1.addWidget(QLabel("Quality:"))
        self.qual_cb=QComboBox(); self.qual_cb.addItems(["Best","Medium","Low"]); r1.addWidget(self.qual_cb)
        r1.addWidget(QLabel("Save:"))
        self.dir_ed=QLineEdit(str(DOWNLOAD_DIR))
        db=QPushButton("📁"); db.setFixedWidth(34); db.clicked.connect(lambda: self.dir_ed.setText(
            QFileDialog.getExistingDirectory(self,"Output",self.dir_ed.text()) or self.dir_ed.text()))
        r1.addWidget(self.dir_ed,1); r1.addWidget(db); v1.addLayout(r1)
        r2=QHBoxLayout()
        self.dl_btn=QPushButton("⬇️ Download"); self.dl_btn.setObjectName("downloadBtn"); self.dl_btn.clicked.connect(self._start)
        self.cancel_btn=QPushButton("✖"); self.cancel_btn.setEnabled(False); self.cancel_btn.clicked.connect(self._cancel)
        r2.addStretch(); r2.addWidget(self.dl_btn); r2.addWidget(self.cancel_btn); v1.addLayout(r2)
        lo.addWidget(g1)
        g2=QGroupBox("📊 Progress"); v2=QVBoxLayout(g2)
        self.info_lbl=QLabel("Ready"); self.info_lbl.setWordWrap(True); v2.addWidget(self.info_lbl)
        self.pbar=QProgressBar(); self.pbar.setValue(0); v2.addWidget(self.pbar)
        self.stat_lbl=QLabel(""); self.stat_lbl.setStyleSheet("color:#888;"); v2.addWidget(self.stat_lbl)
        lo.addWidget(g2)
        g3=QGroupBox("📋 History"); v3=QVBoxLayout(g3)
        self.hist=QListWidget(); self.hist.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.hist.customContextMenuRequested.connect(self._hctx); v3.addWidget(self.hist); lo.addWidget(g3,1)
        self._hm=QMenu()
        self._hm.addAction("📂 Open",self._hopen); self._hm.addAction("📁 Folder",self._hfolder)
        self._hm.addAction("➕ To Library",lambda: self.download_complete.emit(self._hcur() or ""))
        self._hm.addAction("🗑",lambda: self.hist.takeItem(self.hist.currentRow()) if self.hist.currentRow()>=0 else None)
    def _start(self):
        u=self.url.text().strip()
        if not u.startswith(("http://","https://")): QMessageBox.warning(self,"Error","Invalid URL"); return
        dt="audio" if "Audio" in self.type_cb.currentText() else "video"
        self.dl_btn.setEnabled(False); self.cancel_btn.setEnabled(True); self.pbar.setValue(0)
        self._thread=DownloadThread(u,dt,self.qual_cb.currentText().lower(),self.dir_ed.text())
        self._thread.progress.connect(self._on_p); self._thread.finished.connect(self._on_d)
        self._thread.info_ready.connect(self._on_i); self._thread.start()
    def _cancel(self):
        if self._thread: self._thread.cancel(); self.cancel_btn.setEnabled(False)
    def _on_i(self,info):
        t=info.get("title","?"); d=info.get("duration",0)
        self.info_lbl.setText(f"<b>{t}</b><br>{info.get('uploader','')} | {d//60}:{d%60:02d}" if d else f"<b>{t}</b>")
    def _on_p(self,p,t): self.pbar.setValue(p); self.stat_lbl.setText(t)
    def _on_d(self,ok,msg):
        self.dl_btn.setEnabled(True); self.cancel_btn.setEnabled(False)
        if ok:
            self.pbar.setValue(100); self.stat_lbl.setText("✅ Done!")
            ico="🎵" if "Audio" in self.type_cb.currentText() else "🎬"
            it=QListWidgetItem(f"{ico} {Path(msg).name if os.path.exists(msg) else msg}")
            it.setData(Qt.UserRole,msg); self.hist.insertItem(0,it); self.download_complete.emit(msg)
        else: self.stat_lbl.setText(f"❌ {msg}"); self.pbar.setValue(0)
    def _hcur(self):
        it=self.hist.currentItem(); return it.data(Qt.UserRole) if it else None
    def _hctx(self,pos):
        if self.hist.currentItem(): self._hm.exec(self.hist.viewport().mapToGlobal(pos))
    def _hopen(self):
        p=self._hcur()
        if p and os.path.exists(p):
            (os.startfile if sys.platform=="win32" else lambda x: subprocess.Popen(
                ["open" if sys.platform=="darwin" else "xdg-open",x]))(p)
    def _hfolder(self):
        p=self._hcur(); d=str(Path(p).parent) if p and os.path.exists(p) else self.dir_ed.text()
        (os.startfile if sys.platform=="win32" else lambda x: subprocess.Popen(
            ["open" if sys.platform=="darwin" else "xdg-open",x]))(d)

class CompilationWidget(QWidget):
    load_to_player=Signal(list)
    def __init__(self,parent=None): super().__init__(parent); self.available=[]; self.compilation=[]; self._build()
    def _build(self):
        lo=QVBoxLayout(self); lo.setContentsMargins(8,8,8,8)
        top=QHBoxLayout()
        self.name_ed=QLineEdit("My DJ Mix"); top.addWidget(QLabel("Name:")); top.addWidget(self.name_ed,1)
        bsmart=QPushButton("🧠 Smart Mix")
        bsmart.setStyleSheet("background:#e17055;color:white;border:none;border-radius:6px;font-weight:bold;padding:8px 14px;")
        bsmart.clicked.connect(self._smart_mix); top.addWidget(bsmart); lo.addLayout(top)
        sp=QSplitter(Qt.Orientation.Horizontal)
        lg=QGroupBox("📂 Available"); lv=QVBoxLayout(lg)
        self.avail_search=QLineEdit(); self.avail_search.setPlaceholderText("Filter…")
        self.avail_search.textChanged.connect(self._refresh_avail); lv.addWidget(self.avail_search)
        self.avail_scroll=QScrollArea(); self.avail_scroll.setWidgetResizable(True)
        self.avail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.avail_container=QWidget(); self.avail_layout=QVBoxLayout(self.avail_container)
        self.avail_layout.setSpacing(2); self.avail_layout.setContentsMargins(0,0,0,0)
        self.avail_layout.addStretch(); self.avail_scroll.setWidget(self.avail_container)
        lv.addWidget(self.avail_scroll)
        alr=QHBoxLayout()
        baf=QPushButton("📁 Add Files"); baf.clicked.connect(self._add_files)
        baa=QPushButton("➕ Add All"); baa.setObjectName("addCompBtn"); baa.clicked.connect(self._add_all)
        alr.addWidget(baf); alr.addWidget(baa); alr.addStretch(); lv.addLayout(alr)
        sp.addWidget(lg)
        rg=QGroupBox("🎧 Mix Queue"); rv=QVBoxLayout(rg)
        self.comp_scroll=QScrollArea(); self.comp_scroll.setWidgetResizable(True)
        self.comp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.comp_container=QWidget(); self.comp_layout=QVBoxLayout(self.comp_container)
        self.comp_layout.setSpacing(2); self.comp_layout.setContentsMargins(0,0,0,0)
        self.comp_layout.addStretch(); self.comp_scroll.setWidget(self.comp_container)
        rv.addWidget(self.comp_scroll,1)
        self.trans_group=QGroupBox("📊 Transition Analysis"); tg=QVBoxLayout(self.trans_group)
        self.trans_info=QLabel("Click a track to analyze transition from previous")
        self.trans_info.setWordWrap(True); self.trans_info.setStyleSheet("font-size:12px;"); tg.addWidget(self.trans_info)
        tr=QHBoxLayout(); self.camelot_mini=CamelotWheelWidget(); tr.addWidget(self.camelot_mini)
        self.energy_curve=EnergyCurveWidget(); tr.addWidget(self.energy_curve,1); tg.addLayout(tr)
        self.trans_group.setVisible(False); rv.addWidget(self.trans_group)
        cbr=QHBoxLayout()
        for txt,fn in [("🗑 Clear",self._clear),("💾 Save",self._save),("📂 Load",self._load),("🎵 M3U",self._export)]:
            b=QPushButton(txt); b.clicked.connect(fn); cbr.addWidget(b)
        cbr.addStretch()
        bpl=QPushButton("🎧 Send to Mixer")
        bpl.setStyleSheet("background:#00d4ff;color:#1a1a2e;font-weight:bold;border:none;border-radius:8px;padding:10px 20px;")
        bpl.clicked.connect(self._send); cbr.addWidget(bpl); rv.addLayout(cbr)
        sp.addWidget(rg); sp.setSizes([420,530]); lo.addWidget(sp,1)
    def _refresh_avail(self):
        while self.avail_layout.count():
            it=self.avail_layout.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        txt=self.avail_search.text().lower()
        for t in self.available:
            if txt and txt not in t['title'].lower(): continue
            c=TrackCard(t,'available'); c.add_requested.connect(self._add_track)
            self.avail_layout.addWidget(c)
        self.avail_layout.addStretch()
    def _refresh_comp(self):
        while self.comp_layout.count():
            it=self.comp_layout.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        for i,t in enumerate(self.compilation):
            if i>0:
                a=analyze_transition(self.compilation[i-1],t)
                ind=QFrame(); ind.setFixedHeight(4)
                ind.setStyleSheet(f"background:{a['color']};border-radius:2px;")
                ind.setToolTip(f"{a['name']}: {a['score']}%"); self.comp_layout.addWidget(ind)
            c=TrackCard(t,'compilation'); c.remove_requested.connect(self._remove_track)
            c.mousePressEvent=lambda e,idx=i: self._select_trans(idx)
            self.comp_layout.addWidget(c)
        self.comp_layout.addStretch(); self._update_energy()
    def _update_energy(self):
        pts=[(t.get('energy',0.5),t['title'][:12]) for t in self.compilation]
        self.energy_curve.set_points(pts)
        hl={t.get('camelot') for t in self.compilation if t.get('camelot') and t['camelot']!='?'}
        self.camelot_mini.set_highlight(hl)
    def _select_trans(self,idx):
        if idx<=0 or idx>=len(self.compilation): return
        a=analyze_transition(self.compilation[idx-1],self.compilation[idx])
        hl={self.compilation[idx-1].get('camelot',''),self.compilation[idx].get('camelot','')}
        hl.discard(''); hl.discard(None); self.camelot_mini.set_highlight(hl)
        html=f"<span style='color:{a['color']};font-size:15px;font-weight:bold'>{a['name']}</span>"
        html+=f"<br><b>Score: {a['score']}%</b><br><br>"
        for d in a['details']: html+=f"• {d}<br>"
        html+=f"<br><b>Suggested crossfade: {a['cf_seconds']}s</b>"
        html+=f"<br>Key:{a['key_score']}% BPM:{a['bpm_score']}% Energy:{a['energy_score']}%"
        self.trans_info.setText(html); self.trans_group.setVisible(True)
    def add_tracks(self,tracks):
        existing={t['filepath'] for t in self.available}
        for t in tracks:
            if t['filepath'] not in existing:
                self.available.append(t); existing.add(t['filepath'])
        self._refresh_avail()
    def _add_track(self,track):
        if track not in self.compilation:
            self.compilation.append(track); self._refresh_avail(); self._refresh_comp()
    def _remove_track(self,track):
        if track in self.compilation:
            self.compilation.remove(track); self._refresh_avail(); self._refresh_comp()
    def _add_all(self):
        for t in self.available:
            if t not in self.compilation: self.compilation.append(t)
        self._refresh_avail(); self._refresh_comp()
    def _add_files(self):
        f,_=QFileDialog.getOpenFileNames(self,"Add",str(MUSIC_DIR),
            "Audio ("+" ".join("*"+e for e in MUSIC_EXTS)+")")
        for fp in f:
            n=Path(fp).stem; a,t2=("",n) if " - " not in n else n.split(" - ",1)
            self.available.append({'filepath':fp,'title':t2.strip(),'artist':a.strip(),
                'bpm':None,'key':None,'camelot':None,'energy':0.5,'peaks':[]})
        self._refresh_avail()
    def _clear(self):
        if self.compilation and QMessageBox.question(self,"Clear","Remove all?")==QMessageBox.StandardButton.Yes:
            self.compilation.clear(); self._refresh_avail();
                        self._refresh_comp()
            self.trans_group.setVisible(False)

    def _smart_mix(self):
        if len(self.compilation) < 3:
            QMessageBox.information(self, "Smart Mix", "Need 3+ tracks"); return
        self.compilation = smart_auto_mix(self.compilation)
        self._refresh_comp()

    def _save(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Save", str(COMPILATION_DIR / f"{self.name_ed.text()}.json"), "JSON (*.json)")
        if not p: return
        json.dump({'name': self.name_ed.text(), 'tracks': self.compilation},
                  open(p, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    def _load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load", str(COMPILATION_DIR), "JSON (*.json)")
        if not p: return
        try:
            d = json.load(open(p, 'r', encoding='utf-8'))
            self.name_ed.setText(d.get('name', ''))
            self.compilation = d.get('tracks', [])
            self._refresh_comp()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _export(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Export", str(COMPILATION_DIR / f"{self.name_ed.text()}.m3u"), "M3U (*.m3u)")
        if not p: return
        with open(p, 'w', encoding='utf-8') as f:
            f.write(f"#EXTM3U\n#PLAYLIST:{self.name_ed.text()}\n")
            for t in self.compilation:
                dur = AudioAnalyzer.get_duration(t['filepath'])
                f.write(f"#EXTINF:{int(dur)},{t.get('artist', '')} - {t['title']}\n{t['filepath']}\n")

    def _send(self):
        if self.compilation:
            self.load_to_player.emit(self.compilation)


# ═══════════════════════════════════════════════════════════════════
# TAB 4 — DJ PLAYER / MIXER (with BackgroundTransitionWidget)
# ═══════════════════════════════════════════════════════════════════
class DeckWidget(QGroupBox):
    track_ended = Signal()

    def __init__(self, name, color, parent=None):
        super().__init__(parent)
        self._color = color
        self._file = ""
        self.player = QMediaPlayer()
        self.audio = QAudioOutput()
        self.audio.setVolume(1.0)
        self.player.setAudioOutput(self.audio)
        self._playing = False
        self.player.positionChanged.connect(self._pos)
        self.player.durationChanged.connect(self._dur)
        self.player.mediaStatusChanged.connect(self._status)
        self._build(name)

    def _build(self, name):
        self.setTitle(f"🎧 {name}")
        self.setStyleSheet(
            f"QGroupBox{{border:2px solid {self._color};border-radius:10px;"
            f"margin-top:14px;padding-top:18px;font-weight:bold;color:{self._color};font-size:13px;}}"
            f"QGroupBox::title{{subcontrol-origin:margin;left:12px;padding:0 6px;}}")
        lo = QVBoxLayout(self)
        # Info row
        ir = QHBoxLayout()
        self.key_badge = QLabel("—")
        self.key_badge.setStyleSheet(
            f"background:{self._color}22;color:{self._color};font-weight:bold;"
            "font-size:10px;border-radius:4px;padding:2px 5px;min-width:30px;")
        self.key_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ir.addWidget(self.key_badge)
        self.bpm_lbl = QLabel("— BPM")
        self.bpm_lbl.setStyleSheet(
            f"color:{self._color};font-size:11px;font-weight:bold;")
        ir.addWidget(self.bpm_lbl)
        ir.addStretch()
        self.lbl = QLabel("No track")
        self.lbl.setWordWrap(True)
        self.lbl.setStyleSheet(f"color:{self._color};font-size:12px;")
        self.lbl.setMaximumWidth(280)
        ir.addWidget(self.lbl, 1)
        lo.addLayout(ir)
        # Waveform
        self.wave = WaveformBar(color=self._color, num_bars=70, h=32)
        lo.addWidget(self.wave)
        # Time
        self.tlbl = QLabel("0:00 / 0:00")
        self.tlbl.setObjectName("timeLabel")
        self.tlbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lo.addWidget(self.tlbl)
        # Seek
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(
            lambda v: self.player.setPosition(v) if self.player.duration() else None)
        lo.addWidget(self.slider)
        # Volume
        vr = QHBoxLayout()
        vr.addWidget(QLabel("🔊"))
        self.vs = QSlider(Qt.Orientation.Horizontal)
        self.vs.setRange(0, 100)
        self.vs.setValue(100)
        self.vs.valueChanged.connect(self._vol)
        vr.addWidget(self.vs)
        self.vl = QLabel("100%")
        self.vl.setFixedWidth(36)
        vr.addWidget(self.vl)
        lo.addLayout(vr)
        # Controls
        cr = QHBoxLayout()
        cr.addStretch()
        for txt, oid, fn in [
            ("📂", "load", self._load),
            ("⏮", "cue", lambda: (self.player.setPosition(0), self.slider.setValue(0))),
            ("▶", "playBtn", self._toggle),
            ("⏹", "stopBtn", self._stop)
        ]:
            b = QPushButton(txt)
            if oid in ("playBtn", "stopBtn"):
                b.setObjectName(oid)
                b.setFixedSize(44, 44)
            b.clicked.connect(fn)
            cr.addWidget(b)
        cr.addStretch()
        lo.addLayout(cr)

    def load_track(self, fp, camelot=None, bpm=None, peaks=None):
        if os.path.exists(fp):
            self._file = fp
            self.lbl.setText(f"🎵 {Path(fp).stem}")
            self.player.setSource(QUrl.fromLocalFile(fp))
            if peaks:
                self.wave.set_peaks(peaks)
            else:
                threading.Thread(
                    target=lambda: self.wave.set_peaks(
                        AudioAnalyzer.compute_waveform(fp)),
                    daemon=True).start()
            self.key_badge.setText(camelot or "—")
            self.bpm_lbl.setText(f"{bpm:.0f} BPM" if bpm else "— BPM")

    def _load(self):
        f, _ = QFileDialog.getOpenFileNames(
            self, "Load", str(MUSIC_DIR),
            "Audio (" + " ".join("*" + e for e in MUSIC_EXTS) + ")")
        if f:
            self.load_track(f[0])

    def _toggle(self):
        if not self._file:
            return
        if self._playing:
            self.player.pause()
            self._playing = False
            for c in self.findChildren(QPushButton):
                if c.objectName() == "playBtn":
                    c.setText("▶"); break
        else:
            self.player.play()
            self._playing = True
            for c in self.findChildren(QPushButton):
                if c.objectName() == "playBtn":
                    c.setText("⏸"); break

    def _stop(self):
        self.player.stop()
        self._playing = False
        self.slider.setValue(0)
        self.wave.set_playhead(-1)
        for c in self.findChildren(QPushButton):
            if c.objectName() == "playBtn":
                c.setText("▶"); break

    def _vol(self, v):
        self.audio.setVolume(v / 100)
        self.vl.setText(f"{v}%")

    def _pos(self, p):
        if self.player.duration():
            self.slider.blockSignals(True)
            self.slider.setValue(p)
            self.slider.blockSignals(False)
            self.wave.set_playhead(p / self.player.duration())
        c, d = p // 1000, self.player.duration() // 1000
        self.tlbl.setText(f"{c // 60}:{c % 60:02d} / {d // 60}:{d % 60:02d}")

    def _dur(self, d):
        self.slider.setRange(0, d)

    def _status(self, s):
        if s == QMediaPlayer.MediaStatus.EndOfMedia:
            self._playing = False
            self.wave.set_playhead(-1)
            self.track_ended.emit()
            for c in self.findChildren(QPushButton):
                if c.objectName() == "playBtn":
                    c.setText("▶"); break

    def set_volume(self, v):
        self.audio.setVolume(v)
        self.vs.blockSignals(True)
        self.vs.setValue(int(v * 100))
        self.vs.blockSignals(False)
        self.vl.setText(f"{int(v * 100)}%")


class PlayerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        # Background transition widget sits behind everything
        self.bg_widget = BackgroundTransitionWidget(self)
        self.bg_widget.lower()
        self.bg_widget.setGeometry(0, 0, self.width(), self.height())

        lo = QVBoxLayout(self)
        lo.setContentsMargins(8, 8, 8, 8)

        sp = QSplitter(Qt.Orientation.Horizontal)
        self.deck_a = DeckWidget("DECK A", "#00d4ff")
        self.deck_b = DeckWidget("DECK B", "#ff6b6b")
        sp.addWidget(self.deck_a)
        sp.addWidget(self.deck_b)
        sp.setSizes([500, 500])
        lo.addWidget(sp, 1)

        # Crossfader
        mg = QGroupBox("🎛️ Crossfader (Equal-Power Curve)")
        vm = QVBoxLayout(mg)
        cr = QHBoxLayout()
        la = QLabel("A")
        la.setStyleSheet("color:#00d4ff;font-size:20px;font-weight:bold;")
        la.setAlignment(Qt.AlignmentFlag.AlignCenter)
        la.setFixedWidth(28)
        self.cf = QSlider(Qt.Orientation.Horizontal)
        self.cf.setRange(0, 1000)
        self.cf.setValue(0)
        self.cf.setStyleSheet("""
            QSlider::groove:horizontal{border:1px solid #2d2d5e;height:12px;
                background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00d4ff,stop:0.5 #1a1a2e,stop:1 #ff6b6b);border-radius:6px;}
            QSlider::handle:horizontal{background:qradialgradient(
                cx:0.5,cy:0.5,radius:0.5,fx:0.5,fy:0.3,
                stop:0 #ffed4a,stop:1 #ffd700);
                border:2px solid #ffed4a;width:26px;height:26px;
                margin:-8px 0;border-radius:13px;}
            QSlider::sub-page:horizontal{background:transparent;}""")
        self.cf.valueChanged.connect(self._xcf)
        cr.addWidget(la)
        cr.addWidget(self.cf)
        lb = QLabel("B")
        lb.setStyleSheet("color:#ff6b6b;font-size:20px;font-weight:bold;")
        lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lb.setFixedWidth(28)
        cr.addWidget(lb)
        vm.addLayout(cr)

        self.cfl = QLabel("DECK A 100%")
        self.cfl.setObjectName("crossfadeLabel")
        self.cfl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vm.addWidget(self.cfl)

        # Mixer controls
        mr = QHBoxLayout()
        mr.addStretch()
        bsync = QPushButton("🔄 Sync")
        bsync.clicked.connect(self._sync)
        bacf = QPushButton("🔀 Auto-Crossfade A→B")
        bacf.clicked.connect(self._auto_cf)
        bbg = QPushButton("🖼️ BG")
        bbg.setToolTip("Pick a background image")
        bbg.clicked.connect(self._pick_bg)
        bclr = QPushButton("🚫 No BG")
        bclr.clicked.connect(lambda: (
            self.bg_widget.stop_slideshow(),
            self.bg_widget._cur_px = None,
            self.bg_widget.update()))
        for b in (bsync, bacf, bbg, bclr):
            mr.addWidget(b)
        mr.addStretch()
        vm.addLayout(mr)
        lo.addWidget(mg)

        # Track auto-advance
        self._comp = []
        self._ia = 0
        self._ib = 1
        self.deck_a.track_ended.connect(self._adv_a)
        self.deck_b.track_ended.connect(self._adv_b)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.bg_widget.setGeometry(0, 0, self.width(), self.height())

    def load_tracks(self, tracks):
        self._comp = tracks
        self._ia = 0
        self._ib = min(1, len(tracks) - 1)
        if tracks:
            self.deck_a.load_track(
                tracks[0]['filepath'], tracks[0].get('camelot'),
                tracks[0].get('bpm'), tracks[0].get('peaks'))
        if len(tracks) > 1:
            self.deck_b.load_track(
                tracks[1]['filepath'], tracks[1].get('camelot'),
                tracks[1].get('bpm'), tracks[1].get('peaks'))
        self.cf.setValue(0)
        # Auto-assign backgrounds from playlist if available
        bg_playlist = []
        for t in tracks:
            bg_name = t.get('background')
            if bg_name and bg_name in BackgroundManager._images:
                bg_playlist.append((bg_name, t.get('bg_transition', 'Fade')))
        if bg_playlist:
            self.bg_widget.start_slideshow(bg_playlist, 8000)

    def _adv_a(self):
        self._ia += 2
        if self._ia < len(self._comp):
            t = self._comp[self._ia]
            self.deck_a.load_track(
                t['filepath'], t.get('camelot'),
                t.get('bpm'), t.get('peaks'))
            bg = t.get('background')
            if bg and bg in BackgroundManager._images:
                self.bg_widget.set_background(
                    BackgroundManager.get(bg),
                    t.get('bg_transition', 'Fade'))

    def _adv_b(self):
        self._ib += 2
        if self._ib < len(self._comp):
            t = self._comp[self._ib]
            self.deck_b.load_track(
                t['filepath'], t.get('camelot'),
                t.get('bpm'), t.get('peaks'))

    def _xcf(self, v):
        t = v / 1000.0
        # Equal-power crossfade: cos/sin curves — no volume dip
        a = math.cos(t * math.pi / 2)
        b = math.sin(t * math.pi / 2)
        self.deck_a.set_volume(a)
        self.deck_b.set_volume(b)
        ap, bp = int(a * 100), int(b * 100)
        if t < 0.05:
            self.cfl.setText(f"DECK A {ap}%")
        elif t > 0.95:
            self.cfl.setText(f"DECK B {bp}%")
        else:
            self.cfl.setText(f"A {ap}%  ◆  B {bp}%")

    def _sync(self):
        da, db = self.deck_a.player.duration(), self.deck_b.player.duration()
        if da and db:
            self.deck_b.player.setPosition(
                int(self.deck_a.player.position() / da * db))

    def _auto_cf(self):
        self.cf.setValue(0)
        self._afv = 0
        self._aft = QTimer()
        self._aft.timeout.connect(self._af_step)
        self._aft.start(25)

    def _af_step(self):
        self._afv += 2
        if self._afv > 1000:
            self._aft.stop(); return
        self.cf.setValue(self._afv)

    def _pick_bg(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Background", str(BG_CACHE_DIR),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)")
        if p:
            self.bg_widget.set_background(QPixmap(p))

    def set_background(self, px, trans_type=None):
        self.bg_widget.set_background(px, trans_type)


# ═══════════════════════════════════════════════════════════════════
# TAB 5 — BACKGROUND MANAGER
# ═══════════════════════════════════════════════════════════════════
class BackgroundWidget(QWidget):
    set_bg = Signal(QPixmap, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        lo = QVBoxLayout(self)
        lo.setContentsMargins(8, 8, 8, 8)

        # ── Add sources ──
        mg = QGroupBox("➕ Add Background")
        mv = QVBoxLayout(mg)
        r1 = QHBoxLayout()
        bf = QPushButton("📁 File")
        bf.clicked.connect(self._from_file)
        r1.addWidget(bf)
        bc = QPushButton("📋 Clipboard")
        bc.clicked.connect(self._from_clip)
        r1.addWidget(bc)
        r1.addStretch()
        mv.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Data URI:"))
        self.uri_edit = QTextEdit()
        self.uri_edit.setFixedHeight(50)
        self.uri_edit.setPlaceholderText("data:image/png;base64,…")
        r2.addWidget(self.uri_edit, 1)
        mv.addLayout(r2)
        br = QHBoxLayout()
        buri = QPushButton("📥 Load URI")
        buri.clicked.connect(self._from_uri)
        br.addWidget(buri)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("URL:"))
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://…")
        r3.addWidget(self.url_edit, 1)
        burl = QPushButton("⬇ Fetch")
        burl.clicked.connect(self._from_url)
        r3.addWidget(burl)
        mv.addLayout(r3)
        mv.addLayout(br)

        self.preview_lbl = QLabel("Paste Data URI to preview")
        self.preview_lbl.setFixedHeight(80)
        self.preview_lbl.setStyleSheet(
            "border:1px dashed #2d2d5e;border-radius:6px;")
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.uri_edit.textChanged.connect(self._live_preview)
        mv.addWidget(self.preview_lbl)
        lo.addWidget(mg)

        # ── Transition Preview ──
        tg = QGroupBox("🎨 Transition Preview")
        tv = QVBoxLayout(tg)
        self.preview_bg = BackgroundTransitionWidget()
        self.preview_bg.setFixedHeight(200)
        self.preview_bg.setStyleSheet(
            "border:1px solid #2d2d5e;border-radius:6px;")
        self.preview_bg.set_opacity(0.9)
        tv.addWidget(self.preview_bg)

        pr = QHBoxLayout()
        pr.addWidget(QLabel("Type:"))
        self.prev_trans = QComboBox()
        self.prev_trans.addItems(BG_TRANSITIONS)
        self.prev_trans.setCurrentText("Fade")
        pr.addWidget(self.prev_trans)
        pr.addWidget(QLabel("Duration:"))
        self.prev_dur = QSpinBox()
        self.prev_dur.setRange(200, 5000)
        self.prev_dur.setValue(1200)
        self.prev_dur.setSuffix("ms")
        pr.addWidget(self.prev_dur)
        bprev = QPushButton("▶ Preview")
        bprev.clicked.connect(self._preview_trans)
        bprev.setStyleSheet(
            "background:#00d4ff;color:#1a1a2e;border:none;"
            "border-radius:6px;font-weight:bold;")
        pr.addWidget(bprev)
        pr.addStretch()
        tv.addLayout(pr)
        lo.addWidget(tg)

        # ── Gallery ──
        gg = QGroupBox("🖼️ Gallery")
        gv = QVBoxLayout(gg)
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.gallery_container = QWidget()
        self.gallery_grid = QGridLayout(self.gallery_container)
        self.gallery_grid.setSpacing(6)
        self.gallery_grid.setContentsMargins(4, 4, 4, 4)
        self.gallery_scroll.setWidget(self.gallery_container)
        gv.addWidget(self.gallery_scroll, 1)
        lo.addWidget(gg, 1)

        # ── BG Playlist ──
        pg = QGroupBox("🎬 Background Playlist")
        pv = QVBoxLayout(pg)
        self.bg_pl_list = QListWidget()
        self.bg_pl_list.setFixedHeight(120)
        self.bg_pl_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.bg_pl_list.customContextMenuRequested.connect(self._pl_ctx)
        pv.addWidget(self.bg_pl_list)
        plr = QHBoxLayout()
        bapl = QPushButton("➕ Add BG")
        bapl.clicked.connect(self._add_to_pl)
        brpl = QPushButton("➖ Remove")
        brpl.clicked.connect(self._rem_from_pl)
        bup = QPushButton("⬆")
        bup.setFixedWidth(30)
        bup.clicked.connect(self._pl_up)
        bdn = QPushButton("⬇")
        bdn.setFixedWidth(30)
        bdn.clicked.connect(self._pl_down)
        plr.addWidget(bapl)
        plr.addWidget(brpl)
        plr.addWidget(bup)
        plr.addWidget(bdn)
        plr.addWidget(QLabel("Transition:"))
        self.pl_trans = QComboBox()
        self.pl_trans.addItems(BG_TRANSITIONS)
        self.pl_trans.setCurrentText("Fade")
        plr.addWidget(self.pl_trans)
        plr.addStretch()
        pv.addLayout(plr)
        bsl = QPushButton("▶ Start Slideshow on Mixer")
        bsl.setStyleSheet(
            "background:#e17055;color:white;border:none;"
            "border-radius:6px;font-weight:bold;padding:8px 14px;")
        bsl.clicked.connect(self._start_slideshow)
        pv.addWidget(bsl)
        lo.addWidget(pg)

        self._pl_menu = QMenu()
        self._pl_menu.addAction("⬆ Up", self._pl_up)
        self._pl_menu.addAction("⬇ Down", self._pl_down)
        self._pl_menu.addAction("🗑 Remove", self._rem_from_pl)

        self._gallery_names = []
        self._refresh_gallery()

    # ── Add sources ──
    def _from_file(self):
        f, _ = QFileDialog.getOpenFileNames(
            self, "Image", "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)")
        for p in f:
            if BackgroundManager.add_from_file(p):
                self._refresh_gallery()

    def _from_uri(self):
        uri = self.uri_edit.toPlainText().strip()
        if not uri.startswith("data:"):
            QMessageBox.warning(self, "Error", "Not a Data URI"); return
        if BackgroundManager.add_from_data_uri(uri):
            self._refresh_gallery()
            self.uri_edit.clear()
            self.preview_lbl.setText("Paste Data URI to preview")
        else:
            QMessageBox.warning(self, "Error", "Invalid Data URI")

    def _from_clip(self):
        if BackgroundManager.add_from_clipboard(QApplication.clipboard()):
            self._refresh_gallery()
        else:
            QMessageBox.information(
                self, "Clipboard", "No image or Data URI found")

    def _from_url(self):
        url = self.url_edit.text().strip()
        if not url.startswith(("http://", "https://")):
            QMessageBox.warning(self, "Error", "Invalid URL"); return
        if BackgroundManager.add_from_url(url):
            self._refresh_gallery()
            self.url_edit.clear()
        else:
            QMessageBox.warning(self, "Error", "Failed to fetch")

    def _live_preview(self, text):
        text = text.strip()
        if text.startswith("data:"):
            px = BackgroundManager.add_from_data_uri(text)
            if px:
                thumb = BackgroundManager.thumbnail(px)
                if thumb:
                    BackgroundManager.remove(px)
                    self.preview_lbl.setPixmap(
                        thumb.scaled(160, 70,
                                     Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation))
                    return
        self.preview_lbl.setText("Paste Data URI to preview")

    # ── Transition preview ──
    def _preview_trans(self):
        names = BackgroundManager.names()
        if len(names) < 2:
            QMessageBox.information(
                self, "Preview", "Need at least 2 images"); return
        self.preview_bg.set_transition(self.prev_trans.currentText())
        self.preview_bg.set_duration(self.prev_dur.value())
        self.preview_bg._cur_px = BackgroundManager.get(names[0])
        self.preview_bg.update()
        QTimer.singleShot(500, lambda: self.preview_bg.set_background(
            BackgroundManager.get(names[1]),
            self.prev_trans.currentText()))

    # ── Gallery ──
    def _refresh_gallery(self):
        for w in self._gallery_names:
            w.deleteLater()
        self._gallery_names = []
        names = BackgroundManager.names()
        cols = 4
        for i, name in enumerate(names):
            px = BackgroundManager.get(name)
            thumb = BackgroundManager.thumbnail(name)
            if not px:
                continue
            container = QWidget()
            cl = QVBoxLayout(container)
            cl.setContentsMargins(3, 3, 3, 3)
            cl.setSpacing(3)
            tl = QLabel()
            tl.setFixedSize(120, 75)
            if thumb:
                tl.setPixmap(thumb)
            tl.setStyleSheet("border:1px solid #2d2d5e;border-radius:4px;")
            cl.addWidget(tl)
            nl = QLabel(name[:16])
            nl.setStyleSheet("font-size:9px;color:#888;")
            nl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(nl)
            src = BackgroundManager._sources.get(name, '')
            sl = QLabel(f"[{src}]")
            sl.setStyleSheet("font-size:8px;color:#555;")
            sl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(sl)
            br = QHBoxLayout()
            bset = QPushButton("Set")
            bset.setFixedHeight(22)
            bset.setStyleSheet(
                "background:#00d4ff;color:#1a1a2e;border:none;"
                "border-radius:4px;font-size:9px;font-weight:bold;")
            bset.clicked.connect(
                lambda checked, n=name: self._apply_bg(n))
            bapl = QPushButton("+PL")
            bapl.setFixedHeight(22)
            bapl.setStyleSheet(
                "background:#6c5ce7;color:white;border:none;"
                "border-radius:4px;font-size:9px;")
            bapl.clicked.connect(
                lambda checked, n=name: self._quick_add_pl(n))
            bdel = QPushButton("✕")
            bdel.setFixedSize(22, 22)
            bdel.setStyleSheet(
                "background:#5e2d2d;color:#ff4757;border:none;"
                "border-radius:4px;font-size:9px;")
            bdel.clicked.connect(
                lambda checked, n=name: (
                    BackgroundManager.remove(n), self._refresh_gallery()))
            br.addWidget(bset)
            br.addWidget(bapl)
            br.addWidget(bdel)
            cl.addLayout(br)
            self.gallery_grid.addWidget(container, i // cols, i % cols)
            self._gallery_names.append(container)

    def _apply_bg(self, name):
        px = BackgroundManager.get(name)
        if px:
            self.set_bg.emit(px, self.pl_trans.currentText())

    # ── Background Playlist ──
    def _quick_add_pl(self, name):
        tt = self.pl_trans.currentText()
        self.bg_pl_list.addItem(f"  {tt}  →  {name}")
        self.bg_pl_list.item(
            self.bg_pl_list.count() - 1
        ).setData(Qt.UserRole, (name, tt))

    def _add_to_pl(self):
        names = BackgroundManager.names()
        if not names:
            return
        name, ok = QInputDialog.getItem(
            self, "Add to Playlist", "Select image:", names, 0, False)
        if ok:
            self._quick_add_pl(name)

    def _rem_from_pl(self):
        r = self.bg_pl_list.currentRow()
        if r >= 0:
            self.bg_pl_list.takeItem(r)

    def _pl_up(self):
        r = self.bg_pl_list.currentRow()
        if r > 0:
            item = self.bg_pl_list.takeItem(r)
            self.bg_pl_list.insertItem(r - 1, item)
            self.bg_pl_list.setCurrentRow(r - 1)

    def _pl_down(self):
        r = self.bg_pl_list.currentRow()
        if 0 <= r < self.bg_pl_list.count() - 1:
            item = self.bg_pl_list.takeItem(r)
            self.bg_pl_list.insertItem(r + 1, item)
            self.bg_pl_list.setCurrentRow(r + 1)

    def _pl_ctx(self, pos):
        if self.bg_pl_list.currentItem():
            self._pl_menu.exec(
                self.bg_pl_list.viewport().mapToGlobal(pos))

    def _start_slideshow(self):
        playlist = []
        for i in range(self.bg_pl_list.count()):
            data = self.bg_pl_list.item(i).data(Qt.UserRole)
            if data:
                playlist.append(data)
        if not playlist:
            QMessageBox.information(
                self, "Slideshow",
                "Add images to the playlist first"); return
        main = self.window()
        if hasattr(main, 'w_ply'):
            main.w_ply.bg_widget.set_opacity(
                main.w_ply.bg_widget._opacity)
            main.w_ply.bg_widget.start_slideshow(playlist, 5000)
            if hasattr(self, 'statusBar'):
                self.statusBar().showMessage(
                    f"Slideshow started: {len(playlist)} backgrounds")
            if hasattr(main, 'tabs'):
                main.tabs.setCurrentIndex(3)


# ═══════════════════════════════════════════════════════════════════
# DARK THEME QSS
# ═══════════════════════════════════════════════════════════════════
DARK_STYLE = """
QMainWindow{background:#1a1a2e;}
QWidget{background:#1a1a2e;color:#e0e0e0;font-family:'Segoe UI',Arial,sans-serif;font-size:13px;}
QTabWidget::pane{border:1px solid #2d2d5e;border-radius:6px;background:#16213e;padding:4px;}
QTabBar::tab{background:#1a1a2e;color:#8888aa;padding:10px 16px;margin-right:2px;
    border-top-left-radius:6px;border-top-right-radius:6px;border:1px solid #2d2d5e;border-bottom:none;min-width:100px;}
QTabBar::tab:selected{background:#16213e;color:#00d4ff;border-bottom:2px solid #00d4ff;}
QTabBar::tab:hover{color:#00d4ff;background:#1f1f4a;}
QPushButton{background:#2d2d5e;color:#e0e0e0;border:1px solid #3d3d7e;border-radius:6px;padding:6px 12px;}
QPushButton:hover{background:#3d3d7e;border-color:#00d4ff;color:#fff;}
QPushButton:pressed{background:#00d4ff;color:#1a1a2e;}
QLineEdit,QTextEdit{background:#16213e;color:#e0e0e0;border:1px solid #2d2d5e;border-radius:6px;padding:6px 10px;}
QLineEdit:focus,QTextEdit:focus{border-color:#00d4ff;}
QComboBox{background:#16213e;color:#e0e0e0;border:1px solid #2d2d5e;border-radius:6px;padding:6px 10px;}
QComboBox::drop-down{border:none;width:26px;}
QComboBox::down-arrow{image:none;border-left:5px solid transparent;border-right:5px solid transparent;
    border-top:6px solid #00d4ff;margin-right:6px;}
QComboBox QAbstractItemView{background:#16213e;color:#e0e0e0;border:1px solid #2d2d5e;selection-background-color:#2d2d5e;}
QTableWidget{background:#16213e;alternate-background-color:#1a1a3e;color:#e0e0e0;border:1px solid #2d2d5e;
    border-radius:6px;gridline-color:#2d2d5e;}
QTableWidget::item{padding:5px;}QTableWidget::item:selected{background:#2d2d5e;color:#00d4ff;}
QHeaderView::section{background:#1a1a3e;color:#00d4ff;padding:6px;border:1px solid #2d2d5e;font-weight:bold;}
QSlider::groove:horizontal{border:1px solid #2d2d5e;height:6px;background:#16213e;border-radius:3px;}
QSlider::handle:horizontal{background:#00d4ff;border:none;width:16px;height:16px;margin:-5px 0;border-radius:8px;}
QSlider::sub-page:horizontal{background:#00d4ff;border-radius:3px;}
QProgressBar{background:#16213e;border:1px solid #2d2d5e;border-radius:6px;text-align:center;color:#00d4ff;min-height:18px;}
QProgressBar::chunk{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #00d4ff,stop:1 #6c5ce7);border-radius:5px;}
QGroupBox{border:1px solid #2d2d5e;border-radius:8px;margin-top:12px;padding-top:16px;font-weight:bold;color:#00d4ff;}
QGroupBox::title{subcontrol-origin:margin;left:12px;padding:0 8px;}
QListWidget{background:#16213e;color:#e0e0e0;border:1px solid #2d2d5e;border-radius:6px;padding:3px;}
QListWidget::item{padding:6px;border-radius:4px;margin:1px;}
QListWidget::item:selected{background:#2d2d5e;color:#00d4ff;}
QListWidget::item:hover{background:#1f1f4a;}
QScrollBar:vertical{background:#1a1a2e;width:10px;border-radius:5px;}
QScrollBar::handle:vertical{background:#2d2d5e;border-radius:5px;min-height:25px;}
QScrollBar::handle:vertical:hover{background:#3d3d7e;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0;}
QScrollArea{border:none;}
QStatusBar{background:#0f0f23;color:#8888aa;border-top:1px solid #2d2d5e;}
QLabel#timeLabel{font-family:'Consolas','Courier New',monospace;font-size:14px;color:#00d4ff;}
QLabel#crossfadeLabel{font-size:14px;font-weight:bold;color:#ffd700;}
QSpinBox,QDoubleSpinBox{background:#16213e;color:#e0e0e0;border:1px solid #2d2d5e;border-radius:4px;padding:4px;}
QCheckBox{color:#e0e0e0;spacing:6px;}
QCheckBox::indicator{width:16px;height:16px;border:1px solid #2d2d5e;border-radius:3px;background:#16213e;}
QCheckBox::indicator:checked{background:#00d4ff;border-color:#00d4ff;}
QSplitter::handle{background:#2d2d5e;width:3px;}
QToolTip{background:#16213e;color:#e0e0e0;border:1px solid #00d4ff;border-radius:4px;padding:4px;}
"""


# ═══════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "🎧 DJ Mix Studio Pro v3 — Numba-Accelerated Engine")
        self.setMinimumSize(1250, 780)
        self.resize(1440, 900)
        self.setStyleSheet(DARK_STYLE)
        self._build()

    def _build(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        ml = QVBoxLayout(cw)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.w_lib = LibraryWidget()
        self.w_dl = DownloadWidget()
        self.w_cmp = CompilationWidget()
        self.w_ply = PlayerWidget()
        self.w_bg = BackgroundWidget()

        self.tabs.addTab(self.w_lib, "🎵 Library")
        self.tabs.addTab(self.w_dl, "⬇️ Downloads")
        self.tabs.addTab(self.w_cmp, "🎧 Compilation")
        self.tabs.addTab(self.w_ply, "🎛️ Mixer")
        self.tabs.addTab(self.w_bg, "🖼️ Backgrounds")
        ml.addWidget(self.tabs)

        # Build status bar message with engine info
        engine_parts = []
        if HAS_NUMBA:
            engine_parts.append("numba ✓ JIT")
        if HAS_NUMPY:
            engine_parts.append("numpy ✓")
        engine_str = "  |  ".join(engine_parts) if engine_parts else "⚠ pip install numpy numba"
        self.statusBar().showMessage(
            f"Ready  |  16 BG transitions  |  {engine_str}"
            f"  |  ffmpeg + yt-dlp recommended")

        # Wire signals
        self.w_lib.tracks_selected.connect(self._on_tracks)
        self.w_dl.download_complete.connect(self._on_dl)
        self.w_cmp.load_to_player.connect(self.w_ply.load_tracks)
        self.w_bg.set_bg.connect(self.w_ply.set_background)

        # Give tabs access to statusbar
        self.w_lib.statusBar = lambda: self.statusBar()
        self.w_bg.statusBar = lambda: self.statusBar()

        # Auto-scan on startup
        QTimer.singleShot(500, self._auto)

    def _on_tracks(self, tracks):
        self.w_cmp.add_tracks(tracks)
        self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage(f"Added {len(tracks)} track(s)")

    def _on_dl(self, fp):
        if os.path.exists(fp) and Path(fp).suffix.lower() in MUSIC_EXTS:
            self.statusBar().showMessage(f"Downloaded: {Path(fp).name}")

    def _auto(self):
        for d in (MUSIC_DIR, Path.home() / "Music"):
            if d.is_dir():
                self.w_lib.path_edit.setText(str(d))
                self.w_lib._scan()
                break


# ═══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("DJ Mix Studio Pro")

    # App icon
    px = QPixmap(64, 64)
    px.fill(QColor("#1a1a2e"))
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    grad = QRadialGradient(32, 32, 28)
    grad.setColorAt(0, QColor("#00d4ff"))
    grad.setColorAt(1, QColor("#1a1a2e"))
    p.setBrush(grad)
    p.drawEllipse(6, 6, 52, 52)
    p.setBrush(QColor("#1a1a2e"))
    p.drawEllipse(22, 22, 20, 20)
    p.setBrush(QColor("#ffd700"))
    p.drawEllipse(28, 28, 8, 8)
    p.end()
    app.setWindowIcon(QIcon(px))

    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()