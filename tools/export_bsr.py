"""Eksport BS-Roformera (rdzeń bez STFT) do ONNX.

Użycie: python export_bsr.py model.ckpt config.yaml out.onnx
Wagi wczytywane bezpiecznie (weights_only=True), definicja modelu z bsr_model.py.
"""
import sys

import torch
import yaml

from bsr_model import BSRoformerCore


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("tag:yaml.org,2002:python/tuple",
                        lambda l, n: tuple(l.construct_sequence(n)))


def load(ckpt, cfg):
    with open(cfg) as f:
        conf = yaml.load(f, Loader=_Loader)
    model = BSRoformerCore(**conf["model"])
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise SystemExit(f"Brakujące wagi: {missing[:5]}")
    if unexpected:
        print("Pominięte (nieużywane):", sorted({k.split('.')[-1] for k in unexpected}))
    model.eval()
    return model, conf


if __name__ == "__main__":
    ckpt, cfg, out = sys.argv[1:4]
    model, conf = load(ckpt, cfg)
    if "--fp16" in sys.argv:
        model = model.half()
    a = conf["audio"]
    T = a["chunk_size"] // conf["model"]["stft_hop_length"] + 1
    D = 1025 * 2 * 2
    x = torch.randn(1, T, D)
    with torch.no_grad():
        torch.onnx.export(
            model, (x,), out, input_names=["x"], output_names=["mask"],
            dynamic_axes={"x": {0: "b", 1: "t"}, "mask": {0: "b", 1: "t"}}, opset_version=17, dynamo=False,
        )
    print("OK", out, T, D)
