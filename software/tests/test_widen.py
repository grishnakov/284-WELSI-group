"""qvgg/widen.py (squeezed layer 8 -> 16 channels) and the shape-generic parts of recover_psum."""
import torch

from qvgg.calibrate import calibrate_model
from qvgg.models import build_model, make_model_cfg
from qvgg.quant import assert_all_4bit, set_quant_enabled
from qvgg.recover_psum import layouts, psum_check, requant_export
from qvgg.widen import main as widen_main
from qvgg.widen import max_logit_diff, widen_cfg, widen_state

CFG8 = make_model_cfg("vgg16_sq")


def _fp_state(seed=0):
    torch.manual_seed(seed)
    m = build_model(CFG8)
    with torch.no_grad():                      # non-trivial BN statistics
        for p in m.modules():
            if isinstance(p, torch.nn.BatchNorm2d):
                p.running_mean.uniform_(-0.5, 0.5)
                p.running_var.uniform_(0.5, 2.0)
                p.weight.uniform_(0.5, 1.5)
                p.bias.uniform_(-0.2, 0.2)
    return m.state_dict()


def test_widen_cfg():
    new, pos, old = widen_cfg(CFG8["cfg"], 16)
    assert old == 8 and new[pos - 1:pos + 1] == [16, "S16"]
    assert [v for i, v in enumerate(new) if i not in (pos - 1, pos)] == \
        [v for i, v in enumerate(CFG8["cfg"]) if i not in (pos - 1, pos)]


def test_shapes_and_changed_keys():
    sd = _fp_state()
    cfg16, sd16, changed = widen_state(sd, CFG8, 16)
    assert set(changed) == {"features.24.weight", "features.24.weight_quant.step", "features.25.weight",
                            "features.25.bias", "features.25.running_mean", "features.25.running_var",
                            "features.27.weight", "features.29.weight"}
    assert sd16["features.24.weight"].shape == (16, 256, 3, 3)
    assert sd16["features.27.weight"].shape == (16, 16, 3, 3)
    assert sd16["features.29.weight"].shape == (512, 16, 3, 3)
    assert torch.equal(sd16["features.27.weight"][:8, :8], sd["features.27.weight"])
    assert torch.equal(sd16["features.24.weight"][:8], sd["features.24.weight"])
    assert torch.equal(sd16["features.29.weight"][:, :8], sd["features.29.weight"])
    # function-preserving bridge, Kaiming-initialised new rows, default BN for new channels
    assert not sd16["features.27.weight"][:8, 8:].any() and not sd16["features.29.weight"][:, 8:].any()
    assert sd16["features.27.weight"][8:].std() > 0 and sd16["features.24.weight"][8:].std() > 0
    assert torch.equal(sd16["features.25.running_var"][8:], torch.ones(8))
    assert torch.equal(sd16["features.25.running_mean"][8:], torch.zeros(8))
    assert torch.equal(sd16["features.25.weight"][8:], torch.ones(8))
    assert torch.equal(sd16["features.25.bias"][8:], torch.zeros(8))
    m = build_model(cfg16)
    m.load_state_dict(sd16)                    # strict, as train.py --init
    assert m.squeezed_indices == [27] and m.features[27].in_channels == m.features[27].out_channels == 16


def test_logits_unchanged_fp():
    sd = _fp_state()
    cfg16, sd16, _ = widen_state(sd, CFG8, 16)
    assert max_logit_diff(CFG8, sd, cfg16, sd16, quant=False) <= 1e-9


def test_bridge_scale_changes_function():
    sd = _fp_state()
    cfg16, sd16, _ = widen_state(sd, CFG8, 16, bridge_scale=1.0)
    assert sd16["features.27.weight"][:8, 8:].abs().sum() > 0
    assert torch.equal(sd16["features.27.weight"][:8, :8], sd["features.27.weight"])
    assert max_logit_diff(CFG8, sd, cfg16, sd16, quant=False) > 1e-6


def test_logits_unchanged_quantized(student):
    """A calibrated 4-bit checkpoint keeps its function too (steps are copied)."""
    sd = student.state_dict()
    cfg16, sd16, _ = widen_state(sd, CFG8, 16)
    assert max_logit_diff(CFG8, sd, cfg16, sd16, quant=True) <= 1e-9
    m = build_model(cfg16, quant=True)
    m.load_state_dict(sd16)
    assert_all_4bit(m)


def test_calibrated_widened_model_is_4bit_and_exports(calib_batches):
    cfg16, sd16, _ = widen_state(_fp_state(), CFG8, 16)
    m = build_model(cfg16)
    m.load_state_dict(sd16)
    m.eval()
    calibrate_model(m, calib_batches, n_batches=len(calib_batches), device=torch.device("cpu"),
                    log=lambda *a: None)
    set_quant_enabled(m, True)
    assert_all_4bit(m)
    r = psum_check(m, calib_batches[0][:4], exact=True)
    assert tuple(r["x_int"].shape) == (4, 16, 4, 4) and tuple(r["w_int"].shape) == (16, 16, 3, 3)
    rq = requant_export(m, 27, 29, r["psum_int"], r["next_in"])
    assert len(rq["M"]) == len(rq["B"]) == 16 and len(rq["S"]) == 2
    assert rq["codes_int"].shape == rq["codes_torch"].shape == (4, 16, 4, 4)
    assert int(rq["codes_int"].min()) >= 0 and int(rq["codes_int"].max()) <= 15
    assert rq["mismatches_int_vs_torch"] <= rq["n_codes"] // 100


def test_cli_roundtrip(tmp_path):
    sd = _fp_state()
    src, dst = tmp_path / "fp8.pt", tmp_path / "fp16.pt"
    torch.save({"model_cfg": CFG8, "quant": False, "model": sd, "epoch": 1}, src)
    widen_main(["--ckpt", str(src), "--out", str(dst), "--channels", "16"])
    ck = torch.load(dst, map_location="cpu", weights_only=False)
    assert ck["model_cfg"]["cfg"][10:12] == [16, "S16"] and ck["quant"] is False
    build_model(ck["model_cfg"]).load_state_dict(ck["model"])


def test_layouts_8ch_text_unchanged():
    """The 8-channel scales.json layout strings are the committed ones, character for character."""
    assert layouts(8, 8, 4, 4, 3, 3, 1) == {
        "x_int": "[c_in=8][h=4][w=4]", "x_int_padded": "[c_in=8][6][6] zero padded (padding=1)",
        "w_int": "[c_out=8][c_in=8][kh=3][kw=3]",
        "psum_int": "[c_out=8][4][4] pre-ReLU integer accumulator",
        "psum_relu_int": "[c_out=8][4][4] after ReLU",
        "psum_kij": "[kij=kh*3+kw][c_out=8][6][6]: psum_kij[k,o,i,j] = sum_c w[o,c,kh,kw]*x_pad[c,i,j];"
                    " psum_int[o,y,x] = sum_k psum_kij[k,o,y+kh,x+kw]",
        "psum_recovered": "relu(psum_int) * s_x * s_w (float64)",
        "next_in_float": "pre-hooked input of the next layer (float32)",
    }
    assert layouts(16, 16, 4, 4, 3, 3, 1)["w_int"] == "[c_out=16][c_in=16][kh=3][kw=3]"
