import numpy as np
import pytest

from automix.analysis.heads import Head, Heads
from automix.analysis.tagger import AudioTagger, Tags

EMB, PROBS = 8, 4  # tiny stand-ins for the 960-d embedding and 527 AudioSet classes
DIM = EMB + PROBS


def _save(path, classes, kind, layers, tagger="mn10_as", thresholds=None):
    extra = {"thresholds": np.asarray(thresholds, np.float32)} if thresholds is not None else {}
    weights = {}
    for i, (w, b) in enumerate(layers):
        weights[f"W{i}"], weights[f"b{i}"] = np.asarray(w, np.float32), np.asarray(b, np.float32)
    np.savez(path, mean=np.zeros(DIM, np.float32), std=np.ones(DIM, np.float32),
             classes=np.array(classes), kind=kind, tagger=tagger,
             features="embedding+log(probs+1e-4)", eps=1e-4, **weights, **extra)


def _onehot_layer(n_out, picks):
    """Linear layer whose output k reads embedding dimension picks[k]."""
    w = np.zeros((DIM, n_out), np.float32)
    for k, j in enumerate(picks):
        w[j, k] = 10.0
    return w, np.zeros(n_out, np.float32)


def _emb(*hot):
    e = np.zeros(EMB, np.float32)
    e[list(hot)] = 1.0
    return e


PROBS_IN = np.full(PROBS, 0.5, np.float32)


def test_linear_softmax_head(tmp_path):
    _save(tmp_path / "h.npz", ["A", "B", "C"], "softmax", [_onehot_layer(3, [0, 1, 2])])
    head = Head.load(tmp_path / "h.npz")
    p = head(PROBS_IN, _emb(1))
    assert p.shape == (3,) and p.sum() == pytest.approx(1) and p.argmax() == 1
    with pytest.raises(ValueError, match="expects 12 features"):
        head(PROBS_IN, np.zeros(3))


def test_mlp_matches_manual_forward(tmp_path):
    rng = np.random.default_rng(0)
    w0, b0 = rng.normal(size=(DIM, 5)), rng.normal(size=5)
    w1, b1 = rng.normal(size=(5, 2)), rng.normal(size=2)
    _save(tmp_path / "h.npz", ["x", "y"], "sigmoid", [(w0, b0), (w1, b1)])
    emb = rng.normal(size=EMB).astype(np.float32)
    x = np.concatenate([emb, np.log(PROBS_IN + 1e-4)])
    want = 1 / (1 + np.exp(-(np.maximum(x @ w0 + b0, 0) @ w1 + b1)))
    assert np.allclose(Head.load(tmp_path / "h.npz")(PROBS_IN, emb), want, atol=1e-5)


def test_heads_for_another_tagger_are_ignored(tmp_path):
    _save(tmp_path / "genre_head.npz", ["Rock"], "softmax", [_onehot_layer(1, [0])],
          tagger="mn04_as")
    assert not Heads.load(tmp_path, "mn10_as")
    assert Heads.load(tmp_path, "mn04_as").genre is not None


def _tags(**over):
    base = dict(genre="metal", genre_confidence=0.6, genre_top3=[], mood="dark",
                mood_confidence=0.2, has_vocals=False, vocal_confidence=0.01,
                dominant_instrument="Sitar", instrument_confidence=0.1, instruments_top3=[],
                tags=["Heavy metal"], tag_scores=[], tagger="efficientat-mn10_as")
    return Tags(**{**base, **over})


@pytest.fixture
def tagger(tmp_path):
    _save(tmp_path / "genre_head.npz", ["Electronic", "Hip-Hop", "Rock"], "softmax",
          [_onehot_layer(3, [0, 1, 2])])
    _save(tmp_path / "instrument_head.npz", ["drums", "guitar", "voice"], "sigmoid",
          [_onehot_layer(3, [3, 4, 5])], thresholds=[0.6, 0.6, 0.6])
    t = AudioTagger("mn10_as", models_dir=tmp_path)
    assert t.heads and t.version == "mn10_as+heads-1"
    return t


def test_refine_uses_head_genre_and_ui_keys(tagger):
    out = tagger.refine(_tags(genre="pop"), PROBS_IN, _emb(1))
    assert out.genre == "hiphop" and out.genre_top3[0]["genre"] == "hiphop"
    assert {g["genre"] for g in out.genre_top3} == {"hiphop", "edm", "rock"}
    assert out.genre_confidence > 0.9 and out.mood == "dark"  # mood stays AudioSet
    assert out.tagger.endswith("+automix-heads")


def test_refine_keeps_finer_audioset_subgenre(tagger):
    out = tagger.refine(_tags(genre="metal"), PROBS_IN, _emb(2))
    assert out.genre == "metal" and [g["genre"] for g in out.genre_top3].count("metal") == 1


def test_refine_instruments_and_vocals(tagger):
    out = tagger.refine(_tags(), PROBS_IN, _emb(4, 5))
    assert out.has_vocals and out.dominant_instrument == "Guitar"
    assert [i["instrument"] for i in out.instruments_top3] == ["Guitar", "Drums"]  # no voice


def test_refine_keeps_audioset_only_instrument_when_head_finds_none(tagger):
    quiet = tagger.refine(_tags(dominant_instrument="Sitar"), PROBS_IN, _emb())
    assert quiet.dominant_instrument == "Sitar" and not quiet.has_vocals
    covered = tagger.refine(_tags(dominant_instrument="Piano"), PROBS_IN, _emb())
    assert covered.dominant_instrument is None


def test_heads_can_be_disabled(tmp_path, tagger):
    assert not AudioTagger("mn10_as", models_dir=tagger.dir, use_heads=False).heads
