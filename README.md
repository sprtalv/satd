# SATD Minimal Experiment

This repository is a minimal SATD experiment scaffold for a FOA-aligned transfer-attack study.

The main line is:

1. `source_image + target_image + target_keywords`
2. SATD attack with feature-alignment loss on a shared attack backbone
3. Black-box or local caption generation
4. FOA-style keyword scoring, with semantic scoring fields reserved for later integration

The proxy line is optional and exists only as a sanity check for classification-style targeted attacks.

## Design constraints

- `attack_backbone`: used for attack optimization, token hook, and token contribution.
- `eval_encoder`: optional extra feature encoder for auxiliary proxy scores. It is not the source of token contribution unless it is also the attack backbone.
- `caption_model`: used only in the caption stage and never inside the attack loop.

The default FOA-aligned implementation first attempts an `open_clip` ViT visual encoder as the `attack_backbone`. This keeps:

- intermediate patch tokens `z_i`
- alignment loss `L_align = 1 - cos(phi(x_adv), phi(x_target))`

inside the same computation graph, so `grad_{z_i} L_align` is valid.

Fallback mode is supported and implemented as an explicit graph-safety downgrade:

- `attack_backbone.type = timm_vit`
- feature alignment then uses the same timm ViT pooled feature

This fallback is less FOA-aligned than the CLIP-ViT default, but avoids graph disconnects. If `open_clip` intermediate-token attribution is not graph-safe in the current environment, the script logs the issue and switches to the configured fallback backbone instead of silently mixing CLIP loss with DeiT tokens.

Current implementation detail:

- if direct token-gradient attribution is unavailable even on the fallback backbone, the attack runner logs a warning and uses a patch-aggregated input-gradient contribution proxy for that run

This keeps the three-stage pipeline runnable for dry runs, but it is a fallback approximation, not the final preferred SATD attribution path.

## Repository layout

- `configs/minimal_foa.yaml`: FOA-aligned main experiment config
- `configs/minimal_proxy.yaml`: classification proxy sanity-check config
- `scripts/run_minimal_foa_attack.py`: stage 1, generate adversarial images
- `scripts/run_blackbox_caption.py`: stage 2, generate captions from adversarial images
- `scripts/run_foa_score.py`: stage 3, compute keyword-based FOA scores
- `scripts/run_proxy_minimal.py`: classification proxy sanity check

## Three-stage FOA workflow

Stage 1:

```bash
python scripts/run_minimal_foa_attack.py --config configs/minimal_foa.yaml
```

Stage 2:

```bash
python scripts/run_blackbox_caption.py --config configs/minimal_foa.yaml --variant full_satd --model blip
```

Stage 3:

```bash
python scripts/run_foa_score.py --config configs/minimal_foa.yaml
```

## Outputs

Expected layout:

```text
outputs/
  minimal_foa/
    config_used.yaml
    pairs.csv
    attack_metadata.csv
    control_diagnostics.csv
    adv_images/
      <variant>/
    captions/
      <caption_model>/
        <variant>/
      source_clean.csv
      target_clean.csv
    scores/
      keyword_scores.csv
      variant_summary.csv
      semantic_scores.csv
      summary.json
    logs/
  minimal_proxy/
    config_used.yaml
    results.csv
    summary.json
    logs/
```

## Notes

- `keywords.json` parsing is intentionally flexible. If parsing fails, the loader raises a clear error and asks for a sample file.
- `keyword_success` is config-driven. Default is `keyword_hit_count >= 1`.
- Stage 2 supports three caption classes:
  - `mock`: smoke-test only
  - `existing_caption_csv_loader`: load externally prepared captions from CSV or JSONL
  - local model backends such as `blip` when weights are available locally
- `mock` captions do not count as benchmark evidence. By default they are excluded from benchmark summaries unless `caption.allow_mock_benchmark=true` is set explicitly.
- Real caption backends must not read `target_keywords`. Only the smoke-test `mock` backend is allowed to synthesize captions from keywords.
- The first target is a 10-sample dry run. Expand to 100 only after the dry run is stable.
