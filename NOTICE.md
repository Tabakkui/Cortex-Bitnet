# NOTICE — Lizenzen der verwendeten Komponenten

## Dieser Code (Engine, CUDA-Kernel, Tools)
**PolyForm Noncommercial License 1.0.0** — siehe `LICENSE`.
Privat/Hobby/Forschung/Bildung/gemeinnuetzig: kostenlos.
Kommerzielle Nutzung: nur gegen kostenpflichtige Lizenz des Autors.
**Kein Microsoft-Code enthalten:** alle CUDA-Kernel (`bitnet_kernels/*.cu`)
und die gesamte Engine sind Original-Implementierungen dieses Projekts.

## Modellgewichte (nicht Teil dieses Repos)

### BitNet b1.58 2B4T (`checkpoints/model_state_int2_perrow.pt`)
- Quelle: https://huggingface.co/microsoft/BitNet-b1.58-2B-4T
- Lizenz: **MIT** (Microsoft)
- Das perrow-Checkpoint ist ein Repack der originalen int2-Gewichte in
  unser Format (Row-Scales + MS-Interleave), ohne Aenderung an den Werten.

### Falcon3-10B-Instruct-1.58bit (`checkpoints/model_state_int2_falcon10b.pt`)
- Quelle: https://huggingface.co/tiiuae/Falcon3-10B-Instruct-1.58bit
- Lizenz: **TII Falcon License** (KEIN MIT!) —
  https://falconllm.tii.ae/falcon-terms-and-conditions.html
- Vor kommerzieller Nutzung oder Weitergabe der Gewichte die TII-Bedingungen
  pruefen. Konvertierung mit `tools/convert_falcon.py`.

## Tokenizer
- `tokenizer.model`: Llama-3 BPE (Meta, Llama-3-Community-Lizenz)
- `tokenizer_falcon.json`: Falcon3-Tokenizer (TII Falcon License)
