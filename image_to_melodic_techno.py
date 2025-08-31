# image_to_melodic_techno.py
# One-file "Image → Melodic Techno" generator (deterministic from image hash)
# Dependencies: numpy, pillow, soundfile  (optional: opencv-python for nicer edge/orientation)
# Usage:
#   python image_to_melodic_techno.py --image demo.jpg --minutes 7 --bpm 0 --outfile track.wav

import argparse
import io
import math
import hashlib
import numpy as np
from PIL import Image
import soundfile as sf

# --- Optional OpenCV helpers (we fall back if not available) ---
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

SR = 44100  # sample rate
BEATS_PER_BAR = 4

# -------------------------- Image Features --------------------------
def hash_seed_from_bytes(b: bytes) -> int:
    h = hashlib.sha1(b).hexdigest()
    return int(h[:16], 16)  # 64-bit

def pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.uint8)

def rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    # If cv2 exists use it; else do a tiny HSV approx
    if _HAS_CV2:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Simple HSV fallback (not exact, but fine for mapping)
    rgbf = rgb.astype(np.float32)/255.0
    r,g,b = rgbf[...,0], rgbf[...,1], rgbf[...,2]
    cmax = np.max(rgbf, axis=-1)
    cmin = np.min(rgbf, axis=-1)
    delta = cmax - cmin
    H = np.zeros_like(cmax)
    mask = delta > 1e-6
    # Hue
    idx = (mask) & (cmax==r)
    H[idx] = ((g-b)[idx]/(delta[idx]+1e-9)) % 6
    idx = (mask) & (cmax==g)
    H[idx] = ((b-r)[idx]/(delta[idx]+1e-9)) + 2
    idx = (mask) & (cmax==b)
    H[idx] = ((r-g)[idx]/(delta[idx]+1e-9)) + 4
    H = (H/6.0) # 0..1
    S = np.zeros_like(cmax); S[mask] = delta[mask]/(cmax[mask]+1e-9)
    V = cmax
    hsv = np.stack([H*180.0, S, V], axis=-1) # cv2-like: H in 0..180
    return hsv

def simple_edges(gray: np.ndarray) -> np.ndarray:
    if _HAS_CV2:
        return cv2.Canny(gray, 100, 200)
    # Fallback Sobel edge magnitude
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx*gx + gy*gy)
    # Normalize to 0..255 rough
    mag = (255.0 * (mag / (mag.max()+1e-9))).astype(np.uint8)
    return (mag > 64).astype(np.uint8)*255

def orientation_hist(gray: np.ndarray):
    # returns fractions for horizontal/vertical vs diagonal edges
    gy, gx = np.gradient(gray.astype(np.float32))
    ang = np.arctan2(gy, gx)  # -pi..pi
    mag = np.sqrt(gx*gx + gy*gy)
    mag = mag / (mag.max() + 1e-9)
    # bins: H/V (around 0, ±pi/2), Diagonal (around ±pi/4, ±3pi/4)
    # We'll just measure "diagness" as |sin(2*theta)| average
    diagness = np.mean(np.abs(np.sin(2.0*ang)) * mag)
    return float(diagness)  # 0..1 (0 ~ hv lines, 1 ~ diagonal)

def image_features(img: Image.Image) -> dict:
    rgb = pil_to_rgb_np(img)
    hsv = rgb_to_hsv_np(rgb)
    V = hsv[...,2]  # 0..1
    S = hsv[...,1]  # 0..1
    brightness = float(np.mean(V))
    saturation = float(np.mean(S))

    # colorfulness proxy (Hasler–Süsstrunk-ish)
    rg = rgb[...,0].astype(np.float32) - rgb[...,1].astype(np.float32)
    yb = 0.5*(rgb[...,0].astype(np.float32)+rgb[...,1].astype(np.float32)) - rgb[...,2].astype(np.float32)
    colorfulness = float(np.sqrt(rg.var() + yb.var()))

    # grayscale for edges/entropy/symmetry
    gray = (0.2126*rgb[...,0] + 0.7152*rgb[...,1] + 0.0722*rgb[...,2]).astype(np.float32)
    edges = simple_edges((gray/gray.max()*255.0).astype(np.uint8))
    edge_density = float(edges.mean()/255.0)
    # contrast
    if _HAS_CV2:
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        contrast = float(lap.std())
    else:
        gy, gx = np.gradient(gray)
        contrast = float(np.sqrt((gx*gx+gy*gy)).std())

    # entropy (64-bin hist)
    hist, _ = np.histogram(gray, bins=64, range=(0,255))
    p = (hist + 1e-9) / np.sum(hist + 1e-9)
    entropy = float(-(p*np.log2(p)).sum())

    # symmetry
    flip_h = np.flipud(gray)
    flip_v = np.fliplr(gray)
    mse_h = np.mean((gray - flip_h)**2)
    mse_v = np.mean((gray - flip_v)**2)
    symmetry = float(1.0/(1.0 + 0.5*(mse_h+mse_v)/ (gray.var()+1e-9)))

    # dominant hue (0..1)
    hue = (hsv[...,0]/180.0).astype(np.float32)
    hue_mu = float(hue.mean())

    # vertical brightness gradient sign/intensity
    row_mean = V.mean(axis=1)
    # simple slope via first/last
    grad = float(row_mean[-1] - row_mean[0])

    # orientation diagness
    diagness = orientation_hist((gray/gray.max()*255.0).astype(np.uint8))

    return dict(
        brightness=brightness, saturation=saturation, colorfulness=colorfulness,
        edge_density=edge_density, contrast=contrast, entropy=entropy,
        symmetry=symmetry, hue=hue_mu, vgrad=grad, diagness=diagness
    )

# -------------------------- Music Mapping --------------------------
def clamp(x, a, b): return max(a, min(b, x))

def map_to_music_knobs(feat: dict) -> dict:
    # BPM from edges+contrast
    contrast_n = feat['contrast'] / (feat['contrast'] + 30.0)  # soft-norm
    bpm = int(clamp(round(118 + 12*feat['edge_density'] + 6*contrast_n), 118, 130))

    # Key/scale from hue+saturation
    # Minor by default; hue selects root around circle
    # Map hue ∈ [0,1) to 12 semis with a bias to A/D/G# minor
    roots = [57, 62, 68, 61, 65, 60]  # A3, D4, G#4, C#4, F4, C4 (variety)
    idx = int(round(feat['hue'] * (len(roots)-1)))
    root = roots[idx]
    scale = "dorian" if feat['saturation'] > 0.55 else "aeolian"

    # Density for percussion/hats
    if feat['edge_density'] > 0.55:
        density = "busy"
    elif feat['edge_density'] > 0.25:
        density = "medium"
    else:
        density = "sparse"

    # Energy arc: brightness and vgrad
    # brighter and positive gradient → stronger build/finale
    energy_bias = clamp(0.4 + 0.6*feat['brightness'] + 0.3*max(0.0, feat['vgrad']), 0.3, 1.0)

    # Sidechain depth (darker → deeper pump)
    sidechain = 0.25 + 0.5*(1.0 - feat['brightness'])
    # Pad brightness (LPF cutoff)
    pad_cut = 1500 + 10000 * feat['brightness']
    # Melody leapiness from diagonal orientation
    leapiness = clamp(0.15 + 0.7*feat['diagness'], 0.1, 0.85)
    # Variation rate inversely with symmetry
    var_rate = clamp(0.15 + 0.7*(1.0 - feat['symmetry']), 0.1, 0.9)

    return dict(
        bpm=bpm, root=root, scale=scale, density=density,
        energy_bias=energy_bias, sidechain=sidechain, pad_cut=pad_cut,
        leapiness=leapiness, var_rate=var_rate
    )

# -------------------------- Music Theory Helpers --------------------------
AEOLIAN = [0,2,3,5,7,8,10]
DORIAN  = [0,2,3,5,7,9,10]

def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

def scale_degrees(scale_name: str):
    return DORIAN if scale_name == "dorian" else AEOLIAN

def quantize_to_scale(midi_note: int, root: int, scale_name: str) -> int:
    degs = scale_degrees(scale_name)
    # map to nearest note in scale (within octave cycling)
    # compute semitone offset within 12, find nearest allowed
    base = (midi_note - root) % 12
    # find closest degree
    best = min(degs, key=lambda d: min((base-d)%12, (d-base)%12))
    # reconstruct note
    delta = (best - base) % 12
    return midi_note + delta

# -------------------------- Sections & Timing --------------------------
def bars_for_minutes(minutes: float, bpm: float) -> int:
    # bars per minute = bpm / 4
    return int(max(16, round(minutes * (bpm/4.0))))

def seconds_for_bars(bars: int, bpm: float) -> float:
    beats = bars * BEATS_PER_BAR
    return beats * 60.0 / bpm

def samples_for_bars(bars: int, bpm: float) -> int:
    return int(round(seconds_for_bars(bars, bpm) * SR))

def time_to_samp(seconds: float) -> int:
    return int(round(seconds * SR))

# -------------------------- Simple DSP Blocks --------------------------
def one_pole_lowpass(x, cutoff_hz, sr=SR):
    # simple 1-pole lowpass; stable and cheap
    rc = 1.0 / (2*math.pi*max(10.0, cutoff_hz))
    dt = 1.0/sr
    alpha = dt / (rc + dt)
    y = np.empty_like(x)
    acc = 0.0
    for i, xi in enumerate(x):
        acc += alpha * (xi - acc)
        y[i] = acc
    return y

def one_pole_highpass(x, cutoff_hz, sr=SR):
    rc = 1.0 / (2*math.pi*max(10.0, cutoff_hz))
    dt = 1.0/sr
    alpha = rc / (rc + dt)
    y = np.empty_like(x)
    prev_y = 0.0
    prev_x = 0.0
    for i, xi in enumerate(x):
        yi = alpha*(prev_y + xi - prev_x)
        y[i] = yi
        prev_y = yi; prev_x = xi
    return y

def env_ad(length, atk_s, dec_s):
    n = length
    a = int(max(1, atk_s*SR))
    d = int(max(1, dec_s*SR))
    env = np.ones(n, dtype=np.float32)
    if a>0:
        env[:a] = np.linspace(0.0, 1.0, a, endpoint=False)
    # decay to zero
    if d>0:
        tail = np.linspace(1.0, 0.0, d, endpoint=True)
        if d<=n:
            env[:d] = np.minimum(env[:d], tail)
        else:
            env = tail[:n]
    return env

def softclip(x, drive=1.0):
    return np.tanh(drive * x)

def limiter_peak(x, thresh=0.99):
    m = np.max(np.abs(x)) + 1e-12
    if m <= thresh: return x
    return x * (thresh / m)

# -------------------------- Synth Primitives --------------------------
def osc_sine(phase):
    return np.sin(2*np.pi*phase)

def osc_triangle(phase):
    # band-limited-ish triangle via Fourier (odd harmonics)
    out = np.zeros_like(phase, dtype=np.float32)
    H = 15
    for k in range(1, H, 2):
        out += ((-1)**((k-1)//2)) * (1.0/(k*k)) * np.sin(2*np.pi*k*phase)
    return (8/np.pi**2)*out

def osc_saw(phase):
    # mild-bandlimited saw via additive (first N harmonics)
    out = np.zeros_like(phase, dtype=np.float32)
    H = 25
    for k in range(1, H):
        out += (1.0/k) * np.sin(2*np.pi*k*phase)
    return (2/np.pi)*out

def synth_kick(length_s, start_f=100.0, end_f=45.0, punch=0.9):
    n = int(length_s*SR)
    t = np.arange(n)/SR
    # exponential pitch drop
    f = end_f + (start_f - end_f) * np.exp(-8*t)
    phase = np.cumsum(f)/SR
    tone = np.sin(2*np.pi*phase)
    amp = np.exp(-10*t)
    body = tone * amp
    # click
    click = np.exp(-250*t)
    y = 0.8*body + 0.2*click
    y = y * (0.6 + 0.4*punch)
    return y.astype(np.float32)

def synth_hat(length_s):
    n = int(length_s*SR)
    noise = np.random.default_rng(0).standard_normal(n).astype(np.float32)
    y = one_pole_highpass(noise, 8000.0)
    y = y * np.exp(-40.0*np.arange(n)/SR)
    return y

def synth_clap(length_s=0.2):
    n = int(length_s*SR)
    t = np.arange(n)/SR
    y = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    y = one_pole_highpass(y, 2000.0)
    # multi-burst
    delays = [0.0, 0.012, 0.025]
    out = np.zeros_like(y)
    for d in delays:
        k = int(d*SR)
        out[k:k+len(y)-k] += y[:len(y)-k] * np.exp(-25.0*t[:len(y)-k])
    return out*0.6

def synth_note(freq, dur_s, wave="triangle", amp=0.4):
    n = int(dur_s*SR)
    phase = np.cumsum(np.full(n, freq))/SR
    if wave == "triangle":
        x = osc_triangle(phase)
    elif wave == "saw":
        x = osc_saw(phase)
    else:
        x = osc_sine(phase)
    # envelope
    env = env_ad(n, 0.005, max(0.05, 0.25*dur_s))
    y = (x * env * amp).astype(np.float32)
    return y

def synth_pad_chord(freqs, dur_s, cutoff_hz=4000.0, amp=0.3):
    n = int(dur_s*SR)
    out = np.zeros(n, dtype=np.float32)
    detunes = [0.0, +0.01, -0.013]
    for f in freqs:
        for det in detunes:
            phase = np.cumsum(np.full(n, f*(1+det)))/SR
            out += 0.33*osc_saw(phase)
    env = np.linspace(0.0, 1.0, int(0.5*SR), endpoint=False)
    pad_env = np.ones(n, dtype=np.float32)
    pad_env[:len(env)] = env
    pad_env *= np.exp(-np.linspace(0, 1, n)*0.3)
    out = one_pole_lowpass(out, cutoff_hz)
    out *= pad_env * amp
    return out

# -------------------------- Melody Engine --------------------------
def make_motif(rng, root, scale, leapiness):
    # 1 bar motif as 16 steps of scale degrees (rest encoded as None)
    degs = scale_degrees(scale)
    motif = []
    cur = 0
    for i in range(16):
        if rng.random() < 0.15:  # rests
            motif.append(None); continue
        # select step change
        if rng.random() < leapiness:
            step = rng.choice([2,3,4]) * rng.choice([-1,1])
        else:
            step = rng.choice([0,1,-1])
        cur = max(-7, min(7, cur + step))
        # map to note within scale (two octaves around root)
        octave = 12 * (cur // 7)
        degree = degs[cur % 7]
        note = root + octave + degree
        motif.append(note)
    return motif

def motif_to_arp_sequence(rng, motif, bars, pattern="up", density="medium"):
    # Convert motif to a multi-bar note sequence (list of (start_step, length_steps, midi_note))
    # Grid: 16 steps/bar (16th notes)
    steps_per_bar = 16
    total_steps = bars*steps_per_bar
    notes = []
    # density controls step subdivision of arp
    if density == "busy":
        stride = 1   # 16ths
    elif density == "sparse":
        stride = 2   # 8ths
    else:
        stride = 1   # default 16ths

    # derive available notes per bar from motif (collect non-None)
    motif_notes = [m for m in motif if m is not None]
    if not motif_notes:
        motif_notes = [None]

    for s in range(0, total_steps, stride):
        barpos = s % steps_per_bar
        idx = (barpos // max(1, stride)) % max(1, len(motif_notes))
        if motif_notes[0] is None:
            continue
        # pattern transform
        if pattern == "updown":
            # bounce
            seq = motif_notes + motif_notes[::-1][1:-1]
            idx = s % len(seq)
            n = seq[idx]
        elif pattern == "random":
            n = rng.choice(motif_notes)
        else:
            n = motif_notes[idx]
        # occasional octave jump
        if rng.random() < 0.08:
            n += rng.choice([-12, +12])
        # length in steps
        ln = 1 if stride==1 else 2
        notes.append((s, ln, n))
    return notes

def add_variations(rng, notes, bars, var_rate):
    # every 8 bars chance to transpose +/-2 or change length here and there
    steps_per_bar = 16
    for bar in range(0, bars, 8):
        if rng.random() < var_rate:
            trans = rng.choice([-2, +2, 0, 0])
            # apply to notes in this window
            start = bar*steps_per_bar
            end   = (bar+8)*steps_per_bar
            for k in range(len(notes)):
                s, ln, n = notes[k]
                if start <= s < end:
                    notes[k] = (s, ln, n+trans)
    return notes

# -------------------------- Arrangement Plan --------------------------
def make_sections(total_bars, energy_bias):
    # intro 32, build 48, drop 64, break 32, finale remainder (clamped)
    plan = []
    remain = total_bars
    def push(name, bars, energy, roles):
        nonlocal remain
        if remain <= 0: return
        b = min(bars, remain)
        remain -= b
        plan.append((name, b, energy, roles))
    push("intro",  min(32, total_bars//6), 0.3*energy_bias, {"pad":1,"hat":1})
    push("build",  min(48, total_bars//4), 0.6*energy_bias, {"pad":1,"hat":1,"bass":1,"perc":1})
    push("drop",   min(64, total_bars//3), 1.0,             {"pad":1,"hat":1,"bass":1,"perc":1,"kick":1,"arp":1,"clap":1})
    push("break",  min(32, total_bars//6), 0.4,             {"pad":1,"fx":1})
    if remain>0:
        push("finale", remain, 0.9,       {"pad":1,"hat":1,"bass":1,"perc":1,"kick":1,"arp":1,"fx":1,"clap":1})
    return plan

# -------------------------- Rendering --------------------------
def render_track(seed, img_bytes, minutes, user_bpm, outfile):
    rng = np.random.default_rng(seed)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    feat = image_features(img)
    knobs = map_to_music_knobs(feat)
    if user_bpm and user_bpm >= 60:
        knobs['bpm'] = int(user_bpm)

    bpm = knobs['bpm']
    total_bars = bars_for_minutes(minutes, bpm)
    sections = make_sections(total_bars, knobs['energy_bias'])

    # Precompute grid
    total_samples = samples_for_bars(sum(b for _,b,_,_ in sections), bpm)
    L = total_samples
    t = np.arange(L)/SR

    # Stems
    stem_kick = np.zeros(L, dtype=np.float32)
    stem_hat  = np.zeros(L, dtype=np.float32)
    stem_clap = np.zeros(L, dtype=np.float32)
    stem_bass = np.zeros(L, dtype=np.float32)
    stem_pad  = np.zeros(L, dtype=np.float32)
    stem_arp  = np.zeros(L, dtype=np.float32)
    stem_fx   = np.zeros(L, dtype=np.float32)

    # Melody: create motif & arp over the whole song
    motif = make_motif(rng, knobs['root']+12, knobs['scale'], knobs['leapiness'])  # center one octave up
    # choose arp pattern from symmetry/diagness
    if feat['diagness'] > 0.6:
        arp_pat = "updown"
    elif feat['symmetry'] < 0.5:
        arp_pat = "random"
    else:
        arp_pat = "up"
    notes_arp = motif_to_arp_sequence(rng, motif, total_bars, arp_pat, knobs['density'])
    notes_arp = add_variations(rng, notes_arp, total_bars, knobs['var_rate'])

    # Bass: simple root/5th ostinato, synced to bars, with octave moves
    steps_per_bar = 16
    notes_bass = []
    for bar in range(total_bars):
        root_note = quantize_to_scale(knobs['root'], knobs['root'], knobs['scale'])
        fifth = root_note + 7
        pat = [root_note, root_note, fifth, root_note]
        for i, n in enumerate(pat):
            s = bar*steps_per_bar + i*4  # quarter notes
            ln = 4
            # small octave jump on high energy bars
            if (bar//8)%2==1:
                n = n - 12
            notes_bass.append((s, ln, n))

    # Section-wise role scheduling + synth
    cur_bar_pos = 0
    for name, bars, energy, roles in sections:
        sec_start_samp = samples_for_bars(cur_bar_pos, bpm)
        sec_len_samp   = samples_for_bars(bars, bpm)
        sec_end_samp   = sec_start_samp + sec_len_samp

        # ---- Drums ----
        if roles.get("kick", 0) or name in ("build","finale","drop"):
            # 4-on-the-floor kick
            beats = bars * BEATS_PER_BAR
            for b in range(beats):
                # place kick each beat
                bt_time = seconds_for_bars(cur_bar_pos, bpm) + (60.0/bpm)*b
                idx = time_to_samp(bt_time)
                k = synth_kick(0.12, start_f=110.0, end_f=48.0, punch=energy)
                end = min(idx+len(k), L)
                stem_kick[idx:end] += k[:end-idx]

        if roles.get("hat", 0):
            # 8th or 16th hats
            subdiv = 8 if knobs['density']=="sparse" else 16
            total_sub = bars * subdiv
            interval = (60.0/bpm) * (BEATS_PER_BAR/subdiv)
            hat_len = 0.05 if subdiv==16 else 0.07
            hat_hit = synth_hat(hat_len) * (0.2 + 0.2*energy)
            for s in range(total_sub):
                t_hit = seconds_for_bars(cur_bar_pos, bpm) + s*interval
                idx = time_to_samp(t_hit)
                end = min(idx+len(hat_hit), L)
                stem_hat[idx:end] += hat_hit[:end-idx]

        if roles.get("clap", 0):
            # claps on 2 and 4
            beats = bars * BEATS_PER_BAR
            for b in range(beats):
                if b % 4 in (1,3):  # beats 2 and 4
                    t_hit = seconds_for_bars(cur_bar_pos, bpm) + (60.0/bpm)*b
                    idx = time_to_samp(t_hit)
                    c = synth_clap(0.25) * (0.35 + 0.25*energy)
                    end = min(idx+len(c), L)
                    stem_clap[idx:end] += c[:end-idx]

        # ---- Pad chord bed ----
        if roles.get("pad", 0):
            dur = seconds_for_bars(bars, bpm)
            # chord: root, minor third, fifth
            root_hz = midi_to_hz(knobs['root'])
            if knobs['scale']=="dorian":
                third = knobs['root'] + 3  # minor third still
            else:
                third = knobs['root'] + 3
            fifth = knobs['root'] + 7
            freqs = [root_hz, midi_to_hz(third), midi_to_hz(fifth)]
            pad = synth_pad_chord(freqs, dur, cutoff_hz=knobs['pad_cut']*(0.7+0.3*energy), amp=0.25+0.15*energy)
            # gentle filter open over section
            sweep = np.linspace(0.85, 1.0, len(pad))
            pad *= sweep.astype(np.float32)
            idx = sec_start_samp
            end = min(idx+len(pad), L)
            stem_pad[idx:end] += pad[:end-idx]

        # ---- Bassline ----
        if roles.get("bass", 0):
            # render bass notes within this section window
            for (s, ln, n) in notes_bass:
                if not (cur_bar_pos*steps_per_bar <= s < (cur_bar_pos+bars)*steps_per_bar):
                    continue
                # convert steps to time
                step_time = (60.0/bpm) * (1.0/4.0) / (steps_per_bar/BEATS_PER_BAR)  # 16th step duration
                start_time = seconds_for_bars(0, bpm) + (s/(steps_per_bar))* (60.0/bpm)*BEATS_PER_BAR
                dur_s = ln * step_time
                idx = time_to_samp(start_time)
                # sine-like bass w/ short decay
                y = synth_note(midi_to_hz(n), dur_s, wave="sine", amp=0.3+0.2*energy)
                # HPF a bit to remove DC
                y = one_pole_highpass(y, 25.0)
                end = min(idx+len(y), L)
                if end>idx:
                    stem_bass[idx:end] += y[:end-idx]

        # ---- Arp melody ----
        if roles.get("arp", 0):
            for (s, ln, n) in notes_arp:
                if not (cur_bar_pos*steps_per_bar <= s < (cur_bar_pos+bars)*steps_per_bar):
                    continue
                step_time = (60.0/bpm) * (1.0/4.0) / (steps_per_bar/BEATS_PER_BAR)
                start_time = seconds_for_bars(0, bpm) + (s/(steps_per_bar))* (60.0/bpm)*BEATS_PER_BAR
                dur_s = max(ln * step_time, 0.08)
                idx = time_to_samp(start_time)
                y = synth_note(midi_to_hz(n), dur_s, wave="triangle", amp=0.20+0.15*energy)
                y = one_pole_highpass(y, 120.0)  # avoid mud
                end = min(idx+len(y), L)
                if end>idx:
                    stem_arp[idx:end] += y[:end-idx]

        # ---- FX riser/downlifter at edges ----
        if roles.get("fx", 0) or name in ("build","finale"):
            # small riser for last 2 bars of section
            bars_riser = min(2, bars)
            dur = seconds_for_bars(bars_riser, bpm)
            n = int(dur*SR)
            noise = np.random.default_rng(seed+cur_bar_pos).standard_normal(n).astype(np.float32)
            # rising LPF cutoff + pitch (just filter movement here)
            cut_start = 800.0; cut_end = 12000.0
            cuts = np.linspace(cut_start, cut_end, n)
            y = np.copy(noise)
            # simple per-sample varying LPF: chunked for speed
            chunk = 1024
            out = np.zeros(n, dtype=np.float32)
            for i in range(0, n, chunk):
                c = int(min(chunk, n-i))
                out[i:i+c] = one_pole_lowpass(y[i:i+c], cuts[i])
            out *= np.linspace(0.0, 1.0, n).astype(np.float32) * (0.2+0.2*energy)
            idx = sec_end_samp - n
            if idx<0: idx=0
            end = min(idx+n, L)
            stem_fx[idx:end] += out[:end-idx]

        cur_bar_pos += bars

    # ---------------- Sidechain (duck everything except kick) ----------------
    # Build kick envelope
    kick_env = np.abs(stem_kick)
    # smooth
    # attack ~5ms, release ~120ms
    atk = math.exp(-1.0/(SR*0.005))
    rel = math.exp(-1.0/(SR*0.120))
    env = np.zeros_like(kick_env)
    e = 0.0
    for i, x in enumerate(kick_env):
        coef = atk if x > e else rel
        e = coef*e + (1-coef)*x
        env[i] = e
    env /= (env.max()+1e-9)
    depth = float(knobs['sidechain'])  # 0.25..0.75 roughly

    duck = (1.0 - depth*env).astype(np.float32)
    stem_hat *= duck
    stem_clap *= duck
    stem_bass *= duck
    stem_pad *= duck
    stem_arp *= duck
    stem_fx  *= duck

    # ---------------- Mix / Master ----------------
    # Mono low-bass
    def mono_below(x_l, x_r, cutoff=150.0):
        mid = 0.5*(x_l + x_r)
        low = one_pole_lowpass(mid, cutoff)
        high_l = x_l - low
        high_r = x_r - low
        return low + high_l, low + high_r

    # build stereo: make pads/arp slightly wide
    # by decorrelating a copy via tiny phase shift
    def widen(x, amount=0.25):
        # delay right by ~0.6ms for highs
        d = int(0.0006*SR)
        if d<=0: return x, x
        yL = x.copy()
        yR = np.zeros_like(x)
        yR[d:] = x[:-d]
        # highpass to avoid LF image shift
        yR = one_pole_highpass(yR, 300.0)
        yL = (1-amount)*yL + amount*one_pole_highpass(yL, 300.0)
        yR = (1-amount)*yL + amount*yR
        return yL, yR

    # Sum stems
    master = stem_kick + stem_hat + stem_clap + stem_bass + stem_pad + stem_arp + stem_fx
    # Gentle tilt by brightness
    tilt = 0.5 + 0.5*float(feat['brightness'])
    master = one_pole_highpass(master, 25.0)
    master = master * (0.9 + 0.3*tilt)

    # Make stereo
    Lch = master.copy()
    Rch = master.copy()
    # widen pads+arp a bit more
    padL, padR = widen(stem_pad, amount=0.35)
    arpL, arpR = widen(stem_arp, amount=0.45)
    # reconstruct with widened versions
    Lch = stem_kick + stem_hat + stem_clap + stem_bass + padL + arpL + stem_fx
    Rch = stem_kick + stem_hat + stem_clap + stem_bass + padR + arpR + stem_fx

    # mono lows
    Lch, Rch = mono_below(Lch, Rch, 150.0)
    # soft glue & limiter
    stereo = np.stack([Lch, Rch], axis=1)
    stereo = softclip(stereo, drive=1.0)
    stereo = limiter_peak(stereo, 0.98).astype(np.float32)

    sf.write(outfile, stereo, SR, subtype="PCM_16")
    return knobs, feat

# -------------------------- CLI --------------------------
def main():
    ap = argparse.ArgumentParser(description="Image → Melodic Techno (single-file generator)")
    ap.add_argument("--image", required=True, help="path to image")
    ap.add_argument("--minutes", type=float, default=7.0, help="length in minutes (6–8 recommended)")
    ap.add_argument("--bpm", type=int, default=0, help="set BPM (118–130). 0 = auto from image")
    ap.add_argument("--outfile", default="track.wav", help="output WAV path")
    args = ap.parse_args()

    with open(args.image, "rb") as f:
        img_bytes = f.read()
    seed = hash_seed_from_bytes(img_bytes)
    knobs, feat = render_track(seed, img_bytes, args.minutes, args.bpm, args.outfile)

    # Minimal log of what the image decided
    print("\n=== Image → Music ===")
    print(f"Seed: {seed}")
    print(f"Key root (MIDI): {knobs['root']}, Scale: {knobs['scale']}")
    print(f"BPM: {knobs['bpm']}, Density: {knobs['density']}")
    print(f"Sidechain depth: {knobs['sidechain']:.2f}, Pad LPF: {knobs['pad_cut']:.0f} Hz")
    print(f"Leapiness: {knobs['leapiness']:.2f}, Variation rate: {knobs['var_rate']:.2f}")
    print(f"Energy bias: {knobs['energy_bias']:.2f}")
    print("\nSaved:", args.outfile)

if __name__ == "__main__":
    main()
