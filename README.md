# What Spread-Based Misinformation Detectors Learn and How Bots Exploit It

Language models can now write false stories that read like real news, so a lot of
hope rests on detectors that ignore the text and look only at how a story spreads:
who reshared it, from whom, and when. On public benchmarks these content-free
detectors look very accurate. We ask what they actually learn, and whether that
survives someone who controls a few accounts.

**Audit.** We propose the *diffusion fingerprint*, a simple detector whose score is
an exact sum of three parts: how much of the cascade has been seen (context), how
fast the first reshares arrived (burst), and the shape of the reshare tree (branch).
It comes close to boosted trees on the same features (AUC 0.922 against 0.941 on
whole GossipCop cascades), so we can use it to read off what the stronger models
rely on. On GossipCop and Weibo the answer is mostly the burst. Real stories start
much faster: on GossipCop the median real story reaches its fifth reshare after
about 8 minutes, the median fake story after about two hours. This is not explained
by story size or posting date.

**Attacks.** A fast start says how a story was promoted, not whether it is true. So
we add a few bot reshares to fake stories in their first minutes. Ten such bots,
placed at random and with no knowledge of the detector, cut the share of fake
stories caught by boosted trees from 83% to 37%. Graph neural networks fall for the
same trick (Bi-GCN with reshare times goes from 85% to 32%). The same bots make
real stories look even more real.

**Defences do not fix it.** Retraining on attacked fake stories teaches the detector
that an early burst means fake, and it then flags 76% of real stories that receive
50 early reshares. Retraining on attacked stories of both classes protects real
stories, but fake stories are easy to hide again (39% caught with 20 bots). The bots
overwrite the minutes that held the evidence. An anomaly check built on the
fingerprint does not notice the attack either, because an attacked fake story looks
like an ordinary real one.

The takeaway is that a high benchmark AUC can hide both a shortcut and a
vulnerability, and that content-free detectors should be tested against
amplification before they are trusted.

## Files

| File |  |
|---|---|
| `cascades.py` | loads GossipCop and Weibo cascades and cuts them to a view (first k reshares, first h hours, whole cascade) |
| `fingerprint.py` | the three feature parts and the block-diagonal LDA behind the fingerprint |
| `fp_eval.py` | fingerprint, logistic regression, boosted trees and the size and date model on unmodified data |
| `confound_table.py`, `burst_direction.py`, `parts_overlap.py`, `relative_time_audit.py` | the audit: confounds, which class starts faster, and checks on matched stories |
| `redteam.py` | attacks on detectors built on the fingerprint's features |
| `dilemma_stealth.py` | discrediting real stories, one- and two-sided retraining, the anomaly check |
| `gnn_redteam.py`, `cascade_models.py`, `onebot_1h.py` | the same attacks on Bi-GCN, GCN, HierCas and CasDacGCN |
| `weibo_extract.py` | reduces the Weibo files to post ids, parents and times |
| `run_all.sh` | runs every experiment in order |

## Setup

Python 3.10 or newer, CPU only.

```bash
pip install -r requirements.txt
```

## Data

The datasets are not included. Put them here:

| Path | Content | Source |
|---|---|---|
| `data/upfd/gossipcop/raw/` (`A.txt`, `node_graph_id.npy`, `graph_labels.npy`) | GossipCop reshare trees | UPFD (Dou et al. 2021), e.g. via `torch_geometric.datasets.UPFD` |
| `data/upfd_meta/gos_id_time_mapping.pkl`, `gos_id_twitter_mapping.pkl` | reshare times and node ids | the UPFD repository (GNN-FakeNews) |
| `data/fakenewsnet/gossipcop_fake.csv`, `gossipcop_real.csv` | labels | FakeNewsNet (Shu et al. 2020) |
| `data/weibo_raw/` | Weibo event files with every repost, its parent and time | Ma et al. (2016) |
| `data/weibo/weibo_id_label.txt` | Weibo labels | Bi-GCN release (Bian et al. 2020) |

The Weibo files are reduced once to post ids, parents and times. Text and user
fields are dropped and never stored. `run_all.sh` does this on its first run.

## Running

```bash
bash run_all.sh        # every experiment, about 15 hours on 2 CPU cores
```

Each script writes a JSON file into `results/`

```bash
python fp_eval.py --dataset gossipcop --upfd_raw data/upfd/gossipcop/raw --views k:10 --protocols chrono-0.7
python redteam.py --quick
```

`gnn_redteam.py` saves after each model and skips models already in its output
file, delete that file to retrain.

