# Strata — fork `local/opti`

Fork local de [Strata](https://github.com/Niko1221/Strata) (upstream Niko1221) — branche `local/opti`, **jamais poussée**. Base : tag `v0.2.42` (commit `64056e7d7`, engine 0.1.94, HIP). But : optimiser le moteur pour le setup ci-dessous. Tous les patchs sont **opt-in** : inactifs sans leur variable d'env `STRATA_*`, défauts upstream préservés.

## Setup cible

- **CPU / RAM** : i7-10700K · 32 Go DDR4-2400
- **GPU** : 2× AMD RDNA2 **gfx1032** — RX 6600 8 Go (device HIP 0, écrans branchés ; OC : power +20 %, mem 108 %, core 100 %, courbe ventilo) + RX 6600 XT 8 Go (device HIP 1, stock)
- **OS** : Windows, WDDM (driver 32.0.21045.35002) · stockage NVMe
- **Modèle servi** : Qwen4-35B-A3B (GSQ-RCO IQ3_XXS), shape `q4_lite`, en dual 2× (`--gpu 0,1`). La shape `glimmer` (Muse) tourne sur un build upstream sans patch local.

## A. Usage — profil de prod

Launch : `strata serve --profile <config>` (port 8081) ou via le proxy llama-swap (port 9292) ; la config porte les args engine et les env.

- **Dual 2×** : `--gpu 0,1`, split auto selon la VRAM libre (K=24 observé : 6600 = couches 0-23, XT = couches 24-39 + tête + draft MTP).
- **Contexte 256k** : `--max-context 262144` + `STRATA_ARENA_PIN_GIB=2` (**obligatoire en 2×** : sans lui le launch crash — error 719 ; PIN ≥ 7 crash aussi) + keep-free RAM 4 GiB + `STRATA_PIN_RESERVE_MIB=256` + `STRATA_ARENA_RAM_WAIT_S=90`. Viser ≥ 20 Go de RAM dispo au launch.
- **`STRATA_RDNA2_PERF=0` obligatoire** : le preset RDNA2 upstream coûte ~40 % de décodé sur gfx1032. Ne jamais poser `STRATA_WDDM_BUDGET=0` ; éviter `STRATA_SPLIT_OVERLAP=1` (régime MTP dégradé).
- **Prefill** : `--prefill-pipe 768` + table rocBLAS (`STRATA_ROCBLAS_TUNING`, version-lockée rocBLAS 5.8.0.8faffed0f — à régénérer si la DLL change).
- **KV** : `--kv int8`, kv-resident auto (16384) — agrandir la fenêtre ne paie pas.
- **MTP** : `--layer-split 24`, vocab drafter FR 56k (`--mtp-draft-vocab`) + tête draft Q4 (`--mtp-q4 head`), `qwen4_mtp_spec: 4`.
- **Envs de config** : `STRATA_GFX103_DEFAULTS=0`, `STRATA_GFX103_FAST_DEFAULTS=0`, `STRATA_KV_AUTO_RESIDENT=0`, `STRATA_IQ_SUB64=1`, `STRATA_HC_Q8=1`, `STRATA_HC_Q8_DROP_BF16=1`, `STRATA_TSUM=1` + les envs des patchs du fork et les envs upstream activés (section B) + args `--short-read 256 --lookup-max-t 8 --pipeline-windows 2`.

**Perfs de référence** (profil ci-dessus, mesures du 2026-12-30, 3 runs valides chacune) :

- **Mesure standard** (prompt 12 998 tokens) : prefill **1382,7 tok/s** · décodé brut **112,4 tok/s** (normalisé ≈ 120,9) · ms/fen **21,96**.
- **Décode max** (prompt court, 517 tokens) : normalisé **127,9 tok/s** (117,3-129,7) · brut 110,3 tok/s · p MTP 0,614 · ms/fen 21,23 — le contexte long coûte ≈ −5,5 % de décodé.
- **Prefill max** (prompt 202 532 tokens) : **1756,5 tok/s** (1737,0-1757,7) · décodé à 200k : brut 78,5 tok/s (normalisé 88,3).

Toute comparaison ultérieure se fait contre ces chiffres.

## B. Contenu du fork

36 commits au-dessus de `v0.2.42`, tous défaut off :

**Correctifs structurels** — édition de liens Windows HIP (`mem_get_info`) ; ouverture du chemin sub64 IQ sur HIP (`STRATA_IQ_SUB64`) ; extension du skip HC_Q8 aux layer splits multi-GPU (`STRATA_HC_Q8_DROP_BF16`, env nouveau, ~676 Mo rendus au cache experts) ; instrumentation du decode timing.

**Noyaux et chemins RDNA2/gfx103x ajoutés par le fork** (derrière leur env) :

| Env | Rôle |
|---|---|
| `STRATA_PREFILL_BLOCK_STREAM=16` | experts streame du prefill copiés par blocs (1 DMA + 2 events par bloc au lieu d'un par expert) |
| `STRATA_PF_I8_SLIM=1` | tampons FP16 du prefill dimensionnés pour l'int8 (~190 Mo rendus au cache experts par carte) |
| `STRATA_REFILL_FAST=1` | les slots de cache prêtés au prompt reviennent par blocs |
| `STRATA_PATTN_RDNA2=1` | attention QSA du prompt pour gfx103x, une vague par chunk |
| `STRATA_GDN_RDNA2=1` | récurrence GDN du prompt, une vague par 32 colonnes d'état |
| `STRATA_PF_KEEP_F16=1` | les readers du prompt prennent les résultats FP16 rocBLAS tels quels |
| `STRATA_PF_EXPERT_RDNA2=1` | produits int8 des experts sans shared memory |
| `STRATA_RDNA2_MMVQ=1` | projections denses de Qwen4 écrites pour RDNA2 |
| `STRATA_GR_Q8_RDNA2=1` | lecture hyper-connexion avec ses loads en vol |
| `STRATA_VERIFY_DEVICE_HITS=1` | ouvert au layer split : chaque carte trie ses experts résidents depuis sa copie de la table |
| `STRATA_ADAPT_BLOCKS=1` | swaps d'experts d'un round via les blocs pinnés, les deux cartes à la fois |
| `STRATA_DATTN_RDNA2=1` (+ `STRATA_ATTN_MERGE_V2=1`) | attention decode/draft pour gfx103x, une vague par chunk |
| `STRATA_MTP_HC_Q8=1` | hyper-connexions de la couche draft lues en Q8_0 |
| `STRATA_FUSE_LAUNCHES=2` | steps indépendants d'une couche de decode partageant un launch |
| `STRATA_HEAD_PLANES=1` | tête de sortie en deux passes |
| `STRATA_PW_DEVICE_HITS=1` | la carte planifie ses hits avec `--pipeline-windows` |
| `STRATA_ASIDE=8192` | une courte requête d'une autre conversation ne coûte plus sa K/V à la longue (env nouveau) |
| `STRATA_REPLY_IDS=1` | la réponse revient dans l'historique avec les tokens écrits (env nouveau, requiert un patch côté serveur) |

**Envs upstream simplement activés en prod** (aucun code fork) : `STRATA_KV_PREFETCH=1`, `STRATA_IO_THREADS=16`, `STRATA_HEAD_MIX_MULTI=1`, `STRATA_KV_STREAM_FAST=1`, `STRATA_SPLIT_COMMIT_ASYNC=1`, `STRATA_PIPELINE_HIT_MIN=0.35`, `STRATA_PIPELINE_LAZY_CHAIN=1`, `STRATA_PIPELINE_LOOKUP_RUN=1`, `STRATA_PF_ALIAS=1` + args `--short-read 256 --lookup-max-t 8 --pipeline-windows 2`.

Le reste de l'historique du fork = patchs expérimentaux **écartés** (régression, banc ou sans apport) : toujours présents dans le code, inertes sans leur env.

**Builds et rollback** : chaque build déployé correspond à un commit de cette branche ; les builds précédents restent installés. Revenir en arrière = repinner via `engine.pinned` dans le `state.json` de la shape (sous AppData Strata) + retirer les envs/args correspondants.
