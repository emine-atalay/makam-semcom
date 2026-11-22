"""
Phase 3 - real-time transmission of DAC codes over a lossy UDP socket (localhost) with
network emulation, jitter buffer and learned concealment at the receiver.

Sender    : DAC encode -> 12 x 10-bit codes per 20 ms frame -> packet of 4 frames (80 ms):
            8-byte header (seq, n_frames, send time) + 60-byte bit-packed payload, sent in real
            time (one packet every 80 ms). Channel emulator drops packets with the same i.i.d. /
            Gilbert-Elliott model as the offline evaluation and adds random delay
            (base + uniform jitter).
Receiver  : UDP socket thread records arrival times. A packet is used only if it arrives before
            its play-out deadline = capture time + base delay + jitter buffer; late packets count
            as lost. Lost frames are concealed by the trained network (and, for comparison,
            by frame repetition). Latency, loss and audio quality are logged.

  python socket_test.py --run runs/conceal --n 20
  python socket_test.py --run runs/conceal --n 20 --burst
Outputs runs/socket/summary_<iid|burst>.csv, clips_<..>.csv and packets_<..>.csv
"""
import argparse
import heapq
import math
import socket
import struct
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from concealer import Concealer
from evaluate_semcom import pitch_hist, scores
from semcom_model import loss_trace
from train_semcom import get_device, load_dac

warnings.filterwarnings("ignore")
SR, FRAMES, NQ, BITS = 16000, 4, 12, 10
PKT_S = FRAMES * 0.02
HDR = struct.Struct("!IHd")  # seq, n_frames, sender timestamp


def pack_codes(c):            # c: (12, 4) ints < 1024  ->  60 bytes
    bits = ((c.reshape(-1)[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).astype(np.uint8)
    return np.packbits(bits.reshape(-1)).tobytes()


def unpack_codes(b, n_frames):
    bits = np.unpackbits(np.frombuffer(b, np.uint8))[: NQ * n_frames * BITS].reshape(-1, BITS)
    return (bits.astype(np.int64) * (1 << np.arange(BITS - 1, -1, -1))).sum(1).reshape(NQ, n_frames)


class Receiver(threading.Thread):
    def __init__(self, sock):
        super().__init__(daemon=True)
        self.sock, self.got, self.stop = sock, {}, False

    def run(self):
        while not self.stop:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            t = time.perf_counter()
            seq, nf, ts = HDR.unpack(data[:HDR.size])
            self.got[seq] = (t, ts, unpack_codes(data[HDR.size:], nf), nf)


def stream(codes, lost, a, port, rng):
    """send one clip in real time; returns per-packet log and the receiver's packets"""
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", port)); rx_sock.settimeout(0.05)
    rx = Receiver(rx_sock); rx.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    T = codes.shape[1]
    n_pk = math.ceil(T / FRAMES)
    t0 = time.perf_counter() + 0.05
    queue, log = [], []
    for k in range(n_pk):
        cap = t0 + (k + 1) * PKT_S                      # time the 80 ms of audio is complete
        c = codes[:, k * FRAMES:(k + 1) * FRAMES]
        nf = c.shape[1]
        c = np.pad(c, ((0, 0), (0, FRAMES - nf)))
        delay = (a.base_delay_ms + rng.uniform(0, a.jitter_ms)) / 1000
        log.append(dict(seq=k, capture=cap, dropped=bool(lost[k]), net_delay_ms=delay * 1000))
        if not lost[k]:
            heapq.heappush(queue, (cap + delay, k, HDR.pack(k, nf, cap) + pack_codes(c)))
    while queue:
        t_send, k, pkt = heapq.heappop(queue)
        dt = t_send - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
        tx.sendto(pkt, ("127.0.0.1", port))
    time.sleep((a.base_delay_ms + a.jitter_ms) / 1000 + 0.05)
    rx.stop = True; rx.join(); rx_sock.close(); tx.close()
    return log, rx.got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/conceal")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--losses", default="0,0.05,0.1,0.2,0.3")
    ap.add_argument("--burst", action="store_true")
    ap.add_argument("--base-delay-ms", type=float, default=20.0)
    ap.add_argument("--jitter-ms", type=float, default=30.0)
    ap.add_argument("--buffer-ms", type=float, default=40.0, help="jitter buffer; must cover base delay + jitter to avoid late loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=50555)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    dev = get_device(a.device)
    ck = torch.load(Path(a.run) / "best.pt", map_location="cpu", weights_only=False)
    model = Concealer(**ck["cfg"]).to(dev).eval(); model.load_state_dict(ck["model"]); zs = ck["z_scale"]
    dacm = load_dac(dev)
    man = pd.read_csv(Path(a.data) / "manifest.csv")
    man = man[man.split == "test"].sample(n=a.n, random_state=a.seed)
    losses = [float(x) for x in a.losses.split(",")]
    rng = np.random.default_rng(a.seed)
    out = Path("runs/socket"); out.mkdir(parents=True, exist_ok=True)
    mode = "burst" if a.burst else "iid"
    wire_kbps = (HDR.size + NQ * FRAMES * BITS / 8) * 8 / PKT_S / 1000
    print(f"UDP test: {len(man)} clips x {len(losses)} loss rates ({mode}), base delay {a.base_delay_ms} ms, "
          f"jitter 0-{a.jitter_ms} ms, buffer {a.buffer_ms} ms | payload 6.0 kbps, on-wire {wire_kbps:.1f} kbps (+ UDP/IP headers)")
    pk_rows, clip_rows = [], []
    for i, r in enumerate(man.itertuples()):
        ref, _ = sf.read(r.wav, dtype="float32")
        x = torch.from_numpy(ref)[None, None].to(dev)
        with torch.no_grad():
            t = time.perf_counter()
            codes = dacm.encode(dacm.preprocess(x, SR))[1][0].cpu().numpy()
            enc_ms = (time.perf_counter() - t) * 1000
        T = codes.shape[1]; n_pk = math.ceil(T / FRAMES)
        for pl in losses:
            lost = loss_trace(n_pk, pl, a.burst, rng)
            log, got = stream(codes, lost, a, a.port, rng)
            rx_codes = np.zeros_like(codes); recv = np.zeros(n_pk, bool)
            for row in log:
                k = row["seq"]
                g = got.get(k)
                deadline = row["capture"] + (a.base_delay_ms + a.buffer_ms) / 1000
                row.update(arrived=g is not None, late=bool(g is not None and g[0] > deadline),
                           measured_delay_ms=(g[0] - g[1]) * 1000 if g else np.nan, clip_id=r.clip_id, loss=pl)
                if g is not None and not row["late"]:
                    recv[k] = True
                    rx_codes[:, k * FRAMES:k * FRAMES + g[3]] = g[2][:, :g[3]]
                pk_rows.append(row)
            with torch.no_grad():
                t = time.perf_counter()
                z = dacm.quantizer.from_codes(torch.from_numpy(rx_codes)[None].to(dev))[0]
                mask = model.frame_mask(~recv, T, dev)
                y = dacm.decode(model(z / zs, mask) * zs)[0, 0].cpu().numpy()[:len(ref)]
                if dev.type == "mps": torch.mps.synchronize()
                proc_ms = (time.perf_counter() - t) * 1000
                zr = z.clone()
                for f in range(1, T):
                    if mask[0, 0, f] == 0:
                        zr[..., f] = zr[..., f - 1]
                y_rep = dacm.decode(zr)[0, 0].cpu().numpy()[:len(ref)]
            dur_ms = len(ref) / SR * 1000
            d = [p["measured_delay_ms"] for p in log if p.get("arrived")]
            e2e = PKT_S * 1000 + enc_ms / n_pk + (a.base_delay_ms + a.buffer_ms) + model.L * 20 + proc_ms / n_pk
            for name, yy in (("Proposed: DAC 6 kbps + learned concealment", y), ("DAC 6 kbps + frame repeat", y_rep)):
                clip_rows.append(dict(clip_id=r.clip_id, method=name, loss=pl, loss_measured=1 - recv.mean(),
                                      late_packets=sum(p["late"] for p in log), net_delay_ms=np.nanmean(d) if d else np.nan,
                                      e2e_latency_ms=e2e, rtf=(enc_ms + proc_ms) / dur_ms, **scores(ref, yy, False)))
        print(f"  {i+1}/{len(man)} clips", flush=True)
    pk, cl = pd.DataFrame(pk_rows), pd.DataFrame(clip_rows)
    pk.drop(columns=["capture"]).to_csv(out / f"packets_{mode}.csv", index=False)
    cl.to_csv(out / f"clips_{mode}.csv", index=False)
    summ = cl.groupby(["method", "loss"]).agg(loss_measured=("loss_measured", "mean"), late=("late_packets", "sum"),
                                              net_delay_ms=("net_delay_ms", "mean"), e2e_latency_ms=("e2e_latency_ms", "mean"),
                                              rtf=("rtf", "mean"), pesq=("pesq", "mean"), stoi=("stoi", "mean"),
                                              lsd=("lsd", "mean")).round(3)
    summ.to_csv(out / f"summary_{mode}.csv")
    print("\n", summ.to_string())
    print(f"\nRTF < 1 means faster than real time. Saved runs/socket/*_{mode}.csv")


if __name__ == "__main__":
    main()
