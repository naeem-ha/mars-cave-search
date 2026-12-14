"""Read a small window of a HiRISE RDR JP2 over HTTP by fetching only the packets that cover it.
The JP2s are one tile, PCRL order, with PLT markers, so each precinct's bytes can be located exactly.
Packets outside the window are replaced by empty packets (0x00) and the codestream is decoded locally."""
import math, re, struct, requests
UA = {"User-Agent": "mars-cave-search/0.1 (research script)"}
BASE = "https://hirise-pds.lpl.arizona.edu/PDS/RDR"
S = requests.Session(); S.headers.update(UA)
FETCHED = [0]

def url(o, ext):
    ph, orb = o.split("_")[0], int(o.split("_")[1]); lo = orb // 100 * 100
    return f"{BASE}/{ph}/ORB_{lo:06d}_{lo+99:06d}/{o}/{o}_RED.{ext}"

def _req(u, **kw):
    import time
    for k in range(4):
        try:
            return S.get(u, timeout=(30, 120), **kw)
        except requests.RequestException as e:
            if k == 3: raise
            print(f"   retry after {type(e).__name__}", flush=True); time.sleep(15 * (k + 1))

def get(u, a, b):
    r = _req(u, headers={"Range": f"bytes={a}-{b}"})
    assert r.status_code == 206, r.status_code
    FETCHED[0] += len(r.content)
    return r.content

def label(o):
    t = _req(url(o, "LBL")).text; FETCHED[0] += len(t)
    kv = {}
    for k in ("MAP_PROJECTION_TYPE", "A_AXIS_RADIUS", "CENTER_LATITUDE", "CENTER_LONGITUDE", "MAP_SCALE",
              "LINE_PROJECTION_OFFSET", "SAMPLE_PROJECTION_OFFSET", "LINE_LAST_PIXEL", "SAMPLE_LAST_PIXEL",
              "MAXIMUM_LATITUDE", "MINIMUM_LATITUDE", "EASTERNMOST_LONGITUDE", "WESTERNMOST_LONGITUDE",
              "MAP_RESOLUTION", "INCIDENCE_ANGLE", "SUB_SOLAR_AZIMUTH", "NORTH_AZIMUTH"):
        m = re.search(rf"^\s*{k}\s*=\s*\"?([-\w.]+)", t, re.M)
        if m:
            v = m.group(1)
            try: v = float(v)
            except ValueError: pass
            kv[k] = v
    return kv, t

class J2K:
    def __init__(self, o):
        self.o, self.u = o, url(o, "JP2")
        head = get(self.u, 0, (1 << 17) - 1)
        self.cs0 = head.find(b"\xff\x4f\xff\x51")          # SOC+SIZ
        b, i = head, self.cs0
        Lsiz = struct.unpack(">H", b[i+4:i+6])[0]
        (_, self.X, self.Y, xo, yo, self.XT, self.YT, _, _, C) = struct.unpack(">HIIIIIIIIH", b[i+6:i+6+36])
        assert (xo, yo, C) == (0, 0, 1) and (self.XT, self.YT) == (self.X, self.Y)
        j = i + 4 + Lsiz; self.main_segs = [(i, i + 4 + Lsiz)]   # SOC..end of SIZ
        while True:
            m = struct.unpack(">H", b[j:j+2])[0]
            if m == 0xFF90: break
            L = struct.unpack(">H", b[j+2:j+4])[0]
            if m == 0xFF52:
                Scod, prog, layers = struct.unpack(">BBH", b[j+4:j+8])
                self.NL, = struct.unpack(">B", b[j+9:j+10])
                assert prog == 3 and layers == 1 and Scod & 1 and not Scod & 6, (prog, layers, Scod)
                pp = b[j+14:j+14+self.NL+1]
                self.PPx = [v & 15 for v in pp]; self.PPy = [v >> 4 for v in pp]
            if m != 0xFF55:                                     # drop TLM; keep the rest
                self.main_segs.append((j, j + 2 + L))
            j += 2 + L
        self.sot = j
        Lsot, Isot, self.Psot, TP, TN = struct.unpack(">HHIBB", b[j+2:j+12])
        assert (Isot, TP, TN) == (0, 0, 1)
        # tile-part header: collect PLT, find SOD (may need more bytes)
        k = j + 12; lens = []; extra = []
        while True:
            if k + 4 > len(b):
                b = b + get(self.u, len(b), len(b) + (1 << 20) - 1)
            m = struct.unpack(">H", b[k:k+2])[0]
            if m == 0xFF93: break
            L = struct.unpack(">H", b[k+2:k+4])[0]
            while k + 2 + L > len(b):
                b = b + get(self.u, len(b), len(b) + (1 << 20) - 1)
            if m == 0xFF58:
                v = 0
                for byte in b[k+5:k+2+L]:
                    v = (v << 7) | (byte & 0x7F)
                    if not byte & 0x80: lens.append(v); v = 0
            else:
                extra.append(b[k:k+2+L])
            k += 2 + L
        self.head = b; self.tile_extra = extra
        self.data0 = k + 2
        assert sum(lens) == self.Psot - (self.data0 - self.sot), (sum(lens), self.Psot - (self.data0 - self.sot))
        self.lens = lens
        self.off = [0] * len(lens); acc = self.data0
        for n, L in enumerate(lens): self.off[n] = acc; acc += L
        self.order = self._pcrl()
        assert len(self.order) == len(lens), (len(self.order), len(lens))

    def _pcrl(self):
        NL, X, Y = self.NL, self.X, self.Y
        npw, nph = [], []
        for r in range(NL + 1):
            s = 1 << (NL - r)
            tx1, ty1 = -(-X // s), -(-Y // s)
            npw.append(-(-tx1 >> self.PPx[r]) if tx1 else 0); nph.append(-(-ty1 >> self.PPy[r]) if ty1 else 0)
        self.npw, self.nph = npw, nph
        dx = min(1 << (self.PPx[r] + NL - r) for r in range(NL + 1))
        dy = min(1 << (self.PPy[r] + NL - r) for r in range(NL + 1))
        out = []
        for y in range(0, Y, dy):
            for x in range(0, X, dx):
                for r in range(NL + 1):
                    sx, sy = 1 << (self.PPx[r] + NL - r), 1 << (self.PPy[r] + NL - r)
                    if x % sx or y % sy: continue
                    out.append((r, y // sy, x // sx))
        return out

    def plan(self, x0, y0, x1, y1, rmax=None, margin=8):
        """Packet indices needed to decode reference-grid window [x0,x1)x[y0,y1) up to resolution rmax."""
        rmax = self.NL if rmax is None else rmax
        want = set()
        for r in range(rmax + 1):
            s = 1 << (self.NL - r)
            rx0, ry0 = max(0, x0 // s - margin), max(0, y0 // s - margin)
            rx1, ry1 = -(-x1 // s) + margin, -(-y1 // s) + margin
            for py in range(ry0 >> self.PPy[r], min(self.nph[r], ((ry1 - 1) >> self.PPy[r]) + 1)):
                for px in range(rx0 >> self.PPx[r], min(self.npw[r], ((rx1 - 1) >> self.PPx[r]) + 1)):
                    want.add((r, py, px))
        idx = [n for n, key in enumerate(self.order) if key in want]
        return idx, sum(self.lens[n] for n in idx)

    def fetch(self, idx, gap=4096):
        """Fetch the packets (merging nearby byte ranges) and return a decodable raw J2K codestream."""
        idx = sorted(idx); runs = []
        for n in idx:
            a, b = self.off[n], self.off[n] + self.lens[n] - 1
            if runs and a - runs[-1][1] <= gap: runs[-1][1] = max(runs[-1][1], b)
            else: runs.append([a, b])
        got = {}
        for a, b in runs:
            got[a] = get(self.u, a, b)
        def pkt(n):
            a = self.off[n]
            for ra, data in got.items():
                if ra <= a < ra + len(data): return data[a - ra:a - ra + self.lens[n]]
            raise KeyError(n)
        keep = set(idx)
        body = b"".join(pkt(n) if n in keep else b"\x00" for n in range(len(self.lens)))
        main = b"".join(self.head[a:b] for a, b in self.main_segs)
        tile_hdr = b"".join(self.tile_extra)
        psot = 12 + len(tile_hdr) + 2 + len(body)
        sot = struct.pack(">HHHIBB", 0xFF90, 10, 0, psot, 0, 1)
        return main + sot + tile_hdr + b"\xff\x93" + body + b"\xff\xd9", len(runs)
