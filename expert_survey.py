import streamlit as st
import pandas as pd
import os
import smtplib
import ssl
import time
import io
from email.message import EmailMessage
from datetime import datetime
import json
import logging
import re
import random
import html
from collections import Counter
import zipfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESPONSE_BASE_DIR = os.path.join(SCRIPT_DIR, "responses")
ROUND1_DIR = os.path.join(RESPONSE_BASE_DIR, "round1")
ROUND2_DIR = os.path.join(RESPONSE_BASE_DIR, "round2")
RUNTIME_RESPONSE_BASE_DIR = os.path.join(SCRIPT_DIR, "responses_runtime")
ROUND2_RUNTIME_DIR = os.path.join(RUNTIME_RESPONSE_BASE_DIR, "round2")
ROUND_METADATA_FILE = os.path.join(ROUND2_DIR, "round_metadata.json")
NEXT_ROUND_FILENAME = "next_round_items.csv"
FINALIZED_FILENAME = "finalized_items.csv"
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "delphi_data_formatted.csv")
BASELINE_CACHE_CSV = os.path.join(SCRIPT_DIR, "baseline_items_cache.csv")
EXPECTED_ITEM_COUNT = 53
DEFAULT_SUPPORT_CUTOFF = 4
DEFAULT_CONSENSUS_THRESHOLD = 0.85
DEFAULT_IQR_THRESHOLD = 1.0


def ensure_dirs():
    os.makedirs(ROUND1_DIR, exist_ok=True)
    os.makedirs(ROUND2_DIR, exist_ok=True)
    os.makedirs(ROUND2_RUNTIME_DIR, exist_ok=True)


def _can_open_for_write(path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a', encoding='utf-8'):
            pass
        return True
    except Exception:
        return False


def _round2_output_path(file_name):
    primary = os.path.join(ROUND2_DIR, file_name)
    # If a same-name file already exists in iCloud-managed round2, writing may
    # fail on dataless placeholders. Use runtime directory to avoid collisions.
    if os.path.exists(primary):
        return os.path.join(ROUND2_RUNTIME_DIR, file_name)
    if _can_open_for_write(primary):
        return primary
    return os.path.join(ROUND2_RUNTIME_DIR, file_name)


def _round2_read_candidates(file_name):
    # Prefer runtime outputs first because they are guaranteed writable.
    return [
        os.path.join(ROUND2_RUNTIME_DIR, file_name),
        os.path.join(ROUND2_DIR, file_name),
    ]


def load_items(uploaded_file):
    def normalize_name(name):
        return re.sub(r'[^a-z0-9]', '', str(name).lower())

    def read_file(file):
        name = getattr(file, 'name', '')
        if isinstance(name, str):
            if name.lower().endswith(('.xlsx', '.xls')):
                return pd.read_excel(file)
            if name.lower().endswith('.csv'):
                return pd.read_csv(file)
        try:
            file.seek(0)
        except Exception:
            pass
        try:
            return pd.read_csv(file)
        except Exception:
            try:
                file.seek(0)
            except Exception:
                pass
            return pd.read_excel(file)

    if uploaded_file is not None:
        try:
            df = read_file(uploaded_file)
        except Exception as e:
            st.error(f"Unable to read uploaded file: {e}")
            return None
    else:
        df = None

        # Prefer local cache to avoid recurring file permission/auth issues.
        if os.path.exists(BASELINE_CACHE_CSV):
            try:
                df = pd.read_csv(BASELINE_CACHE_CSV)
            except Exception:
                df = None

        if os.path.exists(DEFAULT_CSV):
            try:
                if df is None:
                    df = pd.read_csv(DEFAULT_CSV)
            except Exception:
                alt_xlsx = os.path.join(SCRIPT_DIR, 'Copy of Delphi_analysis_v4.xlsx')
                if os.path.exists(alt_xlsx):
                    try:
                        if df is None:
                            df = pd.read_excel(alt_xlsx)
                    except Exception:
                        pass
        else:
            alt_xlsx = os.path.join(SCRIPT_DIR, 'Copy of Delphi_analysis_v4.xlsx')
            if os.path.exists(alt_xlsx):
                try:
                    if df is None:
                        df = pd.read_excel(alt_xlsx)
                except Exception:
                    pass

        # Fallback: recover item list from any existing response files.
        if df is None:
            candidates = [
                os.path.join(SCRIPT_DIR, 'sample_round1.csv'),
            ]
            if os.path.exists(ROUND1_DIR):
                round1_files = sorted([
                    os.path.join(ROUND1_DIR, f)
                    for f in os.listdir(ROUND1_DIR)
                    if f.endswith('.csv') and f.startswith('round1_')
                ])
                candidates.extend(round1_files)

            for p in candidates:
                try:
                    tmp = pd.read_csv(p)
                    if 'item_id' in tmp.columns and 'item_text' in tmp.columns:
                        df = tmp[['item_id', 'item_text']].dropna().drop_duplicates().reset_index(drop=True)
                        break
                except Exception:
                    continue

        if df is None:
            st.error(
                "No readable default item file found. Please upload a CSV/Excel file. "
                "If files are blocked by macOS, re-authorize folder access first."
            )
            return None

    # Expect columns: item_id, item_text (or similar). Normalize column names.
    item_id_col = None
    item_text_col = None
    for c in df.columns:
        name = normalize_name(c)
        if item_id_col is None and any(k in name for k in ['itemid', 'questionid', 'id', 'no']):
            item_id_col = c
        if item_text_col is None and any(k in name for k in ['itemtext', 'criterion', 'question', 'statement', 'prompt', 'description']):
            item_text_col = c

    if item_id_col is None and len(df.columns) >= 1:
        item_id_col = df.columns[0]
    if item_text_col is None and len(df.columns) >= 2:
        item_text_col = df.columns[1]

    if item_id_col not in df.columns:
        df = df.reset_index().rename(columns={'index': 'item_id'})
        item_id_col = 'item_id'
    if item_text_col not in df.columns:
        df['item_text'] = df.astype(str).apply(lambda r: ' '.join(r.dropna().astype(str)), axis=1)
        item_text_col = 'item_text'

    if item_id_col != 'item_id':
        df = df.rename(columns={item_id_col: 'item_id'})
    if item_text_col != 'item_text':
        df = df.rename(columns={item_text_col: 'item_text'})

    df = df[['item_id', 'item_text']]
    df = df.fillna('')
    return df


def persist_items_cache(df_items):
    if df_items is None or df_items.empty:
        return False
    try:
        cache_df = df_items[['item_id', 'item_text']].copy()
        cache_df = cache_df.dropna().drop_duplicates().reset_index(drop=True)
        cache_df.to_csv(BASELINE_CACHE_CSV, index=False, encoding='utf-8-sig')
        return True
    except Exception:
        return False


def save_responses(expert_name, email, df_responses, round_dir=ROUND1_DIR, prefix='round1'):
    os.makedirs(round_dir, exist_ok=True)
    expert_name = str(expert_name).strip()
    email = str(email).strip()
    if not expert_name:
        raise ValueError('Expert name is required.')
    if not email:
        raise ValueError('Email address is required.')
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    safe_name = re.sub(r'[^0-9a-zA-Z_-]', '_', expert_name)
    fname = f"{prefix}_{safe_name}_{ts}.csv"
    path = os.path.join(round_dir, fname)
    # add metadata columns so admin can track who submitted
    df_responses = df_responses.copy()
    df_responses['expert_name'] = expert_name
    df_responses['email'] = email
    df_responses['submitted_at'] = ts
    df_responses.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_round2_responses(expert_name, email, df_responses):
    return save_responses(expert_name, email, df_responses, round_dir=ROUND2_DIR, prefix='round2')


def aggregate_responses(round_dir=ROUND1_DIR, prefix='round1_'):
    if not os.path.exists(round_dir):
        return None
    all_files = [os.path.join(round_dir, f) for f in os.listdir(round_dir) if f.endswith('.csv') and f.startswith(prefix)]
    files = []
    for f in all_files:
        try:
            df_head = pd.read_csv(f, nrows=0)
            cols = set(df_head.columns.str.lower())
            if 'score' in cols and 'reason' in cols:
                files.append(f)
        except Exception:
            continue
    if not files:
        return None
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_csv(f))
        except Exception:
            # Files can disappear or become unreadable between listing and read.
            continue
    if not dfs:
        return None
    agg = pd.concat(dfs, ignore_index=True)
    if 'reason' in agg.columns:
        agg['reason'] = agg.apply(
            lambda r: _rewrite_legacy_simulated_text(r.get('reason', ''), field_name='reason', score=r.get('score', None)),
            axis=1
        )
    if 'suggestion' in agg.columns:
        agg['suggestion'] = agg.apply(
            lambda r: _rewrite_legacy_simulated_text(r.get('suggestion', ''), field_name='suggestion', score=r.get('score', None)),
            axis=1
        )
    return agg


def load_round2_items():
    df = None
    for path in _round2_read_candidates(NEXT_ROUND_FILENAME):
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            break
        except Exception:
            continue
    if df is None:
        return None
    return df


def load_round_metadata():
    default = {'current_round': 1}
    for path in _round2_read_candidates('round_metadata.json'):
        if not os.path.exists(path):
            continue
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            continue
    return default


def save_round_metadata(metadata):
    out_path = _round2_output_path('round_metadata.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def get_round_status():
    metadata = load_round_metadata()
    current_round = metadata.get('current_round', 1)
    next_round = current_round + 1
    pending_items = load_round2_items()
    return metadata, current_round, next_round, pending_items


def compute_stats(agg_df):
    # expects columns: item_id, item_text, score
    stats = agg_df.groupby(["item_id", "item_text"])['score'].agg(['count', 'mean', 'median', 'std'])
    stats = stats.reset_index()
    return stats


def kendalls_w_from_agg(agg_df):
    """Compute Kendall's W for items x raters if matrix is complete; return W or None."""
    try:
        # pivot to items x raters
        pivot = agg_df.pivot_table(index=['item_id', 'item_text'], columns='expert_name', values='score')
        # require no missing values
        if pivot.isnull().values.any():
            return None
        m = pivot.shape[1]  # raters
        n = pivot.shape[0]  # items
        if m < 2 or n < 2:
            return None
        # rank within each rater (columns)
        ranks = pivot.rank(axis=0, method='average')
        R = ranks.sum(axis=1)  # sum of ranks per item
        R_bar = R.mean()
        S = ((R - R_bar) ** 2).sum()
        W = 12 * S / (m**2 * (n**3 - n))
        return float(W)
    except Exception:
        return None


def compute_consensus_from_agg(agg_df, support_cutoff=4, consensus_threshold=0.85, iqr_threshold=1.0, compute_kendall=False):
    """
    Compute per-item statistics and consensus using combined rules.
    Consensus rule (default): support_pct >= consensus_threshold AND IQR <= iqr_threshold.
    support_cutoff: scores >= this count as supporting (e.g., 4 or 5).
    consensus_threshold: proportion (0-1) required to declare consensus.
    iqr_threshold: numeric threshold for IQR (e.g., 1 on 1-5 scale).
    If compute_kendall is True and data matrix is complete, returns 'kendall_w' key with W value.
    Returns DataFrame with stats and consensus boolean (support_pct in 0-1).
    """
    def support_pct(group):
        total = len(group)
        if total == 0:
            return 0.0
        sup = (group['score'] >= support_cutoff).sum()
        return sup / total

    def iqr(group):
        try:
            q1 = group['score'].quantile(0.25)
            q3 = group['score'].quantile(0.75)
            return q3 - q1
        except Exception:
            return float('nan')

    g = agg_df.groupby(["item_id", "item_text"]).apply(lambda d: pd.Series({
        'n': len(d),
        'support_pct': support_pct(d),
        'mean': d['score'].mean(),
        'median': d['score'].median(),
        'std': d['score'].std(),
        'q1': d['score'].quantile(0.25),
        'q3': d['score'].quantile(0.75),
        'iqr': iqr(d),
    }), include_groups=False)

    # also collect reasons per item
    reasons = agg_df.groupby(["item_id", "item_text"]).apply(
        lambda d: " | ".join(
            d[["expert_name","score","reason"]].apply(
                lambda r: f"{r['expert_name']} ({int(r['score']) if pd.notnull(r['score']) else ''}): {r['reason']}",
                axis=1
            ).tolist()
        ), include_groups=False
    )
    reasons = reasons.reset_index().rename(columns={0: 'reasons'})
    g = g.reset_index().merge(reasons, on=["item_id","item_text"], how='left')

    # agreement levels using combined rule (support_pct fraction)
    def agreement_level(row):
        sp = row['support_pct']
        iqr_v = row.get('iqr', float('nan'))
        if pd.isna(iqr_v):
            # fallback to support-only rule
            if sp >= consensus_threshold:
                return 'Consensus'
            elif sp >= 0.60:
                return 'Partial consensus'
            else:
                return 'Disagreement'
        if (sp >= consensus_threshold) and (iqr_v <= iqr_threshold):
            return 'Consensus'
        if sp >= 0.60:
            return 'Partial consensus'
        return 'Disagreement'

    g['agreement_level'] = g.apply(agreement_level, axis=1)
    g['support_pct'] = g['support_pct'].round(3)
    g['consensus'] = g['agreement_level'] == 'Consensus'

    # optional Kendall's W
    kendall_w = None
    if compute_kendall:
        kendall_w = kendalls_w_from_agg(agg_df)
    if kendall_w is not None:
        g.attrs = {'kendall_w': kendall_w}

    return g


def get_finalization_guidance(consensus_df, target_min=30, target_max=35):
    if consensus_df is None or consensus_df.empty:
        return {
            'status': 'no-data',
            'message': 'No data available to compute finalization guidance.',
            'n_consensus': 0,
            'suggested_items': pd.DataFrame(),
        }

    n_consensus = int((consensus_df['agreement_level'] == 'Consensus').sum())
    if target_min <= n_consensus <= target_max:
        return {
            'status': 'on-target',
            'message': f'Consensus count {n_consensus} is within target range ({target_min}-{target_max}).',
            'n_consensus': n_consensus,
            'suggested_items': pd.DataFrame(),
        }

    if n_consensus < target_min:
        gap = target_min - n_consensus
        candidates = consensus_df[consensus_df['agreement_level'] == 'Partial consensus'].copy()
        if not candidates.empty:
            candidates = candidates.sort_values(['support_pct', 'iqr'], ascending=[False, True]).head(gap)
        return {
            'status': 'below-target',
            'message': f'Consensus count {n_consensus} is below target; promote approximately {gap} high-potential partial items next round.',
            'n_consensus': n_consensus,
            'suggested_items': candidates,
        }

    overflow = n_consensus - target_max
    candidates = consensus_df[consensus_df['agreement_level'] == 'Consensus'].copy()
    if not candidates.empty:
        candidates = candidates.sort_values(['support_pct', 'iqr'], ascending=[True, False]).head(overflow)
    return {
        'status': 'above-target',
        'message': f'Consensus count {n_consensus} is above target; review approximately {overflow} borderline consensus items.',
        'n_consensus': n_consensus,
        'suggested_items': candidates,
    }


def generate_next_round_csv(consensus_df, out_name=NEXT_ROUND_FILENAME):
    """
    From consensus DataFrame, keep items without consensus and write CSV for next round.
    Includes aggregated reasons and per-expert details so experts can see feedback.
    """
    to_send = consensus_df[consensus_df['consensus'] == False].copy()
    if to_send.empty:
        return None
    # ensure columns
    cols = ['item_id', 'item_text', 'agreement_level', 'n', 'support_pct', 'mean', 'median', 'reasons']
    for c in cols:
        if c not in to_send.columns:
            to_send[c] = ''
    out_path = _round2_output_path(out_name)
    # percent as human-readable
    to_send['support_pct'] = (to_send['support_pct'] * 100).round(1)
    # write CSV with reasons included
    to_send.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def generate_next_round_excel(consensus_df, out_name='next_round_items.xlsx'):
    to_send = consensus_df[consensus_df['consensus'] == False].copy()
    if to_send.empty:
        return None
    cols = ['item_id', 'item_text', 'agreement_level', 'n', 'support_pct', 'mean', 'median', 'reasons']
    for c in cols:
        if c not in to_send.columns:
            to_send[c] = ''
    out_path = _round2_output_path(out_name)
    to_send['support_pct'] = (to_send['support_pct'] * 100).round(1)
    to_send[cols].to_excel(out_path, index=False)
    return out_path


def save_finalized_items(consensus_df, out_name=FINALIZED_FILENAME):
    final = consensus_df[consensus_df['consensus']].copy()
    if final.empty:
        return None
    cols = ['item_id', 'item_text', 'agreement_level', 'n', 'support_pct', 'mean', 'median', 'reasons']
    for c in cols:
        if c not in final.columns:
            final[c] = ''
    out_path = _round2_output_path(out_name)
    final['support_pct'] = (final['support_pct'] * 100).round(1)
    final.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def _truncate_text(text, max_chars=240):
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars-3].rstrip() + '...'


def _summarize_reasons(group, max_total_chars=400):
    reasons = []
    total = 0
    for _, row in group.iterrows():
        expert_name = str(row.get('expert_name', 'Expert')).strip() or 'Expert'
        score = int(row['score']) if pd.notnull(row['score']) else ''
        reason = str(row.get('reason', '')).strip()
        if not reason:
            continue
        snippet = _truncate_text(reason, max_chars=120)
        part = f"{expert_name} ({score}): {snippet}"
        if total + len(part) + 3 > max_total_chars:
            reasons.append('...')
            break
        reasons.append(part)
        total += len(part) + 3
    return ' | '.join(reasons)


def _summarize_suggestions(group, max_total_chars=500):
    suggestions = []
    total = 0
    for _, row in group.iterrows():
        expert_name = str(row.get('expert_name', 'Expert')).strip() or 'Expert'
        suggestion = str(row.get('suggestion', '')).strip()
        if not suggestion:
            continue
        snippet = _truncate_text(suggestion, max_chars=140)
        part = f"{expert_name}: {snippet}"
        if total + len(part) + 3 > max_total_chars:
            suggestions.append('...')
            break
        suggestions.append(part)
        total += len(part) + 3
    return ' | '.join(suggestions)


def _rewrite_legacy_simulated_text(text, field_name='reason', score=None):
    sentence = str(text).replace('\n', ' ').strip()
    if not sentence:
        return ''

    def _safe_score(v):
        try:
            return int(float(v))
        except Exception:
            return 3

    score_v = _safe_score(score)

    def _reason_by_score(item_id, expert):
        if score_v >= 4:
            pool = [
                f"I support item {item_id} because it provides practical control value for safe deployment decisions in real settings, based on {expert}'s perspective.",
                f"I rated item {item_id} positively because the requirement is actionable and supports reliable AI governance outcomes, according to {expert}.",
            ]
        elif score_v == 3:
            pool = [
                f"I gave item {item_id} a neutral score because the direction is reasonable but key implementation details still need clarification, according to {expert}.",
                f"I am neutral on item {item_id} because it is relevant yet not specific enough for consistent evaluation in practice, based on {expert}'s review.",
            ]
        else:
            pool = [
                f"I rated item {item_id} low because the wording remains too ambiguous for consistent enforcement across teams, according to {expert}.",
                f"I do not support item {item_id} in its current form because it lacks measurable compliance conditions for practical use, based on {expert}'s view.",
            ]
        return random.choice(pool)

    def _suggestion_by_score(item_id):
        if score_v >= 4:
            pool = [
                f"Please keep item {item_id} and add one concise implementation example to improve adoption speed.",
                f"Please retain item {item_id} and include a lightweight audit checklist for consistent execution.",
            ]
        elif score_v == 3:
            pool = [
                f"Please refine item {item_id} by clarifying scope boundaries and evidence expectations in plain terms.",
                f"Please add one measurable threshold to item {item_id} so reviewers can apply it consistently.",
            ]
        else:
            pool = [
                f"Please redesign item {item_id} with explicit decision rules and minimum compliance requirements.",
                f"Please rewrite item {item_id} with narrower scope and testable criteria before formal adoption.",
            ]
        return random.choice(pool)

    reason_match = re.fullmatch(r"Simulated reason by\s+([A-Za-z0-9_-]+)\s+for item\s+([0-9]+)", sentence)
    if reason_match:
        expert = reason_match.group(1)
        item_id = reason_match.group(2)
        return _reason_by_score(item_id, expert)
    suggestion_match = re.fullmatch(r"Simulated suggestion by\s+([A-Za-z0-9_-]+)\s+for item\s+([0-9]+)", sentence)
    if suggestion_match:
        item_id = suggestion_match.group(2)
        return _suggestion_by_score(item_id)
    # If it still looks like placeholder content, replace with a meaningful single sentence.
    if sentence.lower().startswith('simulated ') and ' for item ' in sentence.lower():
        if field_name == 'suggestion':
            return _suggestion_by_score('this item')
        return _reason_by_score('this item', 'the reviewer')
    return sentence


def _normalize_to_single_sentence(text):
    value = _rewrite_legacy_simulated_text(text)
    if not value:
        return ''
    value = re.sub(r'\s+', ' ', str(value).strip())
    if value and value[-1] not in '.!?':
        value = value + '.'
    return value


def _clean_topic_snippet(text, max_words=14):
    cleaned = re.sub(r'\s+', ' ', str(text).strip())
    words = cleaned.split()
    if len(words) > max_words:
        words = words[:max_words]
    return ' '.join(words)


def _collect_expert_field(group, field_name, include_score=False):
    parts = []
    for _, row in group.iterrows():
        expert_name = str(row.get('expert_name', 'Expert')).strip() or 'Expert'
        value = _normalize_to_single_sentence(row.get(field_name, ''))
        if not value:
            continue
        if include_score:
            score = int(row['score']) if pd.notnull(row.get('score')) else ''
            parts.append(f"{expert_name} ({score}): {value}")
        else:
            parts.append(f"{expert_name}: {value}")
    return ' | '.join(parts)


def _normalize_sentence_key(text):
    s = _normalize_to_single_sentence(text).lower().strip()
    s = re.sub(r'[^a-z0-9\s]', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def _collect_anonymous_themes(group, field_name, max_items=6):
    bucket = {}
    for _, row in group.iterrows():
        sentence = _normalize_to_single_sentence(row.get(field_name, ''))
        if not sentence:
            continue
        key = _normalize_sentence_key(sentence)
        if not key:
            continue
        if key not in bucket:
            bucket[key] = {'sentence': sentence, 'count': 0}
        bucket[key]['count'] += 1
    if not bucket:
        return ''
    ranked = sorted(bucket.values(), key=lambda x: (-x['count'], -len(x['sentence'])))[:max_items]
    return ' | '.join([f"{r['sentence']} (mentioned by {r['count']} experts)" for r in ranked])


def _score_distribution_text(group):
    score_series = pd.to_numeric(group.get('score'), errors='coerce').dropna().astype(int)
    if score_series.empty:
        return ''
    counts = Counter(score_series.tolist())
    return ', '.join([f"{score}:{counts.get(score, 0)}" for score in [1, 2, 3, 4, 5]])


def _sentence_tokens(text):
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'to', 'of', 'for', 'in', 'on', 'with', 'is', 'are',
        'be', 'this', 'that', 'it', 'as', 'by', 'from', 'at', 'can', 'should', 'will', 'we',
        'our', 'your', 'their', 'was', 'were', 'has', 'have', 'had', 'not', 'but', 'if', 'so'
    }
    s = _normalize_sentence_key(text)
    tokens = [t for t in s.split() if t and t not in stop_words and len(t) > 2]
    return set(tokens)


def _jaccard_similarity(a, b):
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    if union == 0:
        return 0.0
    return inter / union


def _generate_theme_title(key_terms, representative_suggestion=''):
    key = _normalize_sentence_key(str(key_terms).replace(',', ' '))
    rep = _normalize_sentence_key(representative_suggestion)
    text = f"{key} {rep}".strip()

    title_rules = [
        (['optional', 'mandatory', 'evidence', 'proof'], 'Evidence Requirement Scope'),
        (['interpreted', 'definition', 'term', 'wording'], 'Definition Clarity and Consistency'),
        (['compliance', 'enforcement', 'audit', 'monitoring'], 'Compliance and Enforcement Criteria'),
        (['cross border', 'jurisdiction', 'country', 'region'], 'Cross Border Applicability'),
        (['transparency', 'disclosure', 'reporting', 'documentation'], 'Transparency and Documentation'),
        (['risk', 'harm', 'safety', 'impact'], 'Risk and Impact Framing'),
        (['feasible', 'practical', 'implement', 'cost'], 'Implementation Feasibility'),
        (['example', 'case', 'scenario', 'illustration'], 'Need for Practical Examples'),
        (['consistency', 'standard', 'uniform', 'alignment'], 'Standardization and Consistency'),
        (['timeline', 'phase', 'staged', 'deadline'], 'Timeline and Phasing'),
    ]

    best_title = ''
    best_hits = 0
    for keywords, title in title_rules:
        hits = 0
        for kw in keywords:
            if kw in text:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_title = title

    if best_title:
        return best_title

    fallback_tokens = [t for t in _sentence_tokens(f"{key_terms} {representative_suggestion}") if len(t) >= 4]
    fallback_tokens = sorted(fallback_tokens)[:2]
    if fallback_tokens:
        return 'Theme: ' + ' and '.join([t.title() for t in fallback_tokens])
    return 'General Refinement Suggestions'


def generate_suggestion_theme_cluster_report(agg_df, out_name='suggestion_theme_clusters.csv', min_themes=3, max_themes=5):
    if agg_df is None:
        return None, None
    field_name = 'suggestion' if 'suggestion' in agg_df.columns else ('reason' if 'reason' in agg_df.columns else None)
    if field_name is None:
        return None, None

    comments = []
    for _, row in agg_df.iterrows():
        s = _normalize_to_single_sentence(row.get(field_name, ''))
        if s and len(_sentence_tokens(s)) >= 2:
            comments.append(s)
    if not comments:
        return None, None

    # Model on unique comments to reduce duplicated-template bias,
    # then restore true mention counts in the final cluster stats.
    comment_counts = pd.Series(comments).value_counts()
    unique_comments = comment_counts.index.tolist()

    min_themes = max(2, int(min_themes))
    max_themes = max(min_themes, int(max_themes))
    n_comments = len(unique_comments)
    max_k = min(max_themes, max(2, n_comments - 1))
    min_k = min(min_themes, max_k)

    if n_comments < 4:
        # Tiny sample fallback.
        rows = []
        for i, s in enumerate(unique_comments[:max_themes], start=1):
            key_terms = ', '.join(list(_sentence_tokens(s))[:5]) or 'general refinement'
            rows.append({
                'theme_id': f'T{i}',
                'mentions': int(comment_counts.get(s, 1)),
                'theme_title': _generate_theme_title(key_terms, s),
                'key_terms': key_terms,
                'representative_suggestion': s,
                'sample_suggestions': s,
            })
        theme_df = pd.DataFrame(rows)
    else:
        vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            max_features=5000,
        )
        X = vectorizer.fit_transform(unique_comments)

        best_k = min_k
        best_score = -1.0
        best_labels = None
        for k in range(min_k, max_k + 1):
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(X)
            unique_labels = len(set(labels.tolist()))
            if unique_labels < 2:
                continue
            try:
                score = silhouette_score(X, labels)
            except Exception:
                score = -1.0
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels

        if best_labels is None:
            model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
            best_labels = model.fit_predict(X)
        else:
            model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
            model.fit(X)

        terms = vectorizer.get_feature_names_out()
        rows = []
        for cluster_id in range(best_k):
            idxs = [i for i, l in enumerate(best_labels.tolist()) if l == cluster_id]
            if not idxs:
                continue

            centroid = model.cluster_centers_[cluster_id]
            top_term_idx = centroid.argsort()[::-1][:5]
            key_terms = ', '.join([terms[j] for j in top_term_idx if centroid[j] > 0])

            # Representative: closest comment to centroid by dot product.
            scores = []
            for i in idxs:
                row_vec = X[i].toarray().ravel()
                sim = float(row_vec @ centroid)
                scores.append((sim, unique_comments[i]))
            representative = sorted(scores, key=lambda t: t[0], reverse=True)[0][1]
            sample_candidates = sorted(
                [unique_comments[i] for i in idxs],
                key=lambda s: int(comment_counts.get(s, 1)),
                reverse=True,
            )
            sample = ' | '.join(sample_candidates[:3])

            if not key_terms.strip():
                key_terms = ', '.join(list(_sentence_tokens(representative))[:5]) or 'general refinement'

            mentions = int(sum(int(comment_counts.get(unique_comments[i], 1)) for i in idxs))

            rows.append({
                'theme_id': f'T{cluster_id + 1}',
                'mentions': mentions,
                'theme_title': _generate_theme_title(key_terms, representative),
                'key_terms': key_terms,
                'representative_suggestion': representative,
                'sample_suggestions': sample,
            })

        theme_df = pd.DataFrame(rows).sort_values('mentions', ascending=False).reset_index(drop=True)
    out_path = _round2_output_path(out_name)
    theme_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    return theme_df, out_path


def generate_anonymous_export_zip(consensus_df, agg_df, target_min=30, target_max=35, out_name='anonymous_export_bundle.zip'):
    if consensus_df is None or agg_df is None:
        return None

    paths = {}
    paths['next_round_csv'] = generate_next_round_csv(consensus_df, out_name='next_round_items.csv')
    paths['next_round_xlsx'] = generate_next_round_excel(consensus_df, out_name='next_round_items.xlsx')
    paths['feedback_html'] = generate_feedback_html(consensus_df, agg_df, out_name='feedback_report.html', anonymous=True)
    paths['final_doc'] = generate_final_report_doc(consensus_df, agg_df, out_name='final_report.doc', anonymous=True)
    paths['expert_doc'] = generate_expert_suggestions_doc(agg_df, out_name='expert_suggestions_response.doc', anonymous=True)
    _, paths['suggestions_csv'] = generate_suggestion_collection_report(agg_df, out_name='suggestions_by_item.csv', anonymous=True)
    _, paths['themes_csv'] = generate_suggestion_theme_cluster_report(agg_df, out_name='suggestion_theme_clusters.csv', min_themes=3, max_themes=5)

    guidance = get_finalization_guidance(consensus_df, target_min=int(target_min), target_max=int(target_max))
    summary_path = _round2_output_path('anonymous_workflow_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('Anonymous Delphi Workflow Summary\n')
        f.write('Generated: ' + datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ') + '\n\n')
        f.write(guidance.get('message', '') + '\n')
    paths['summary_txt'] = summary_path

    zip_path = _round2_output_path(out_name)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for _, p in paths.items():
            if p and os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    return zip_path


def _is_complete_sentence(text):
    sentence = str(text).strip()
    if not sentence:
        return False
    if len(sentence) < 8:
        return False
    if sentence[-1] not in '.!?':
        return False
    if len(sentence.split()) < 3:
        return False
    if not re.search(r'[A-Za-z]', sentence):
        return False
    return True


def generate_suggestion_collection_report(agg_df, out_name='suggestions_by_item.csv', anonymous=False):
    if agg_df is None:
        return None, None
    field_name = 'suggestion' if 'suggestion' in agg_df.columns else ('reason' if 'reason' in agg_df.columns else None)
    if field_name is None:
        return None, None
    if anonymous:
        report = agg_df.groupby(['item_id', 'item_text']).apply(
            lambda d: _collect_anonymous_themes(d, field_name), include_groups=False
        ).reset_index().rename(columns={0: 'suggestions'})
    else:
        report = agg_df.groupby(['item_id', 'item_text']).apply(
            lambda d: _collect_expert_field(d, field_name, include_score=(field_name == 'reason')), include_groups=False
        ).reset_index().rename(columns={0: 'suggestions'})
    out_path = _round2_output_path(out_name)
    report.to_csv(out_path, index=False, encoding='utf-8-sig')
    return report, out_path


def _simulate_score_by_profile(profile):
    if profile == 'Strict':
        return random.choices([2, 3, 4, 5], weights=[0.25, 0.45, 0.25, 0.05], k=1)[0]
    if profile == 'Balanced':
        return random.choices([2, 3, 4, 5], weights=[0.10, 0.30, 0.45, 0.15], k=1)[0]
    return random.choices([3, 4, 5], weights=[0.20, 0.45, 0.35], k=1)[0]


def _simulate_reason_and_suggestion(item_text, score, profile, expert_name, item_id):
    topic = _clean_topic_snippet(item_text, max_words=14)
    rng = random.Random(f"{expert_name}|{item_id}|{score}|{profile}")
    perspective = {
        'Strict': 'From a governance and compliance perspective',
        'Balanced': 'From a balanced implementation perspective',
        'Pragmatic': 'From an operational deployment perspective',
    }.get(profile, 'From an implementation perspective')
    reason_map = {
        5: [
            f"{perspective}, I rated this item highly because {topic.lower()} directly supports safe, reliable, and auditable AI use. The requirement is specific enough to implement without introducing unnecessary operational ambiguity.",
            f"{perspective}, this standard deserves a high score because it is clear, practical, and aligned with responsible AI governance. In a real rollout, this criterion would help teams justify decisions and maintain stakeholder trust.",
        ],
        4: [
            f"{perspective}, I support this standard because it addresses a real control gap, although minor wording refinement would improve consistency. The current intent is strong, but examples would help implementation teams interpret edge cases.",
            f"{perspective}, this item is strong and useful, and I gave it a supportive score because it can be applied in real projects. I still see moderate interpretation variance across departments if guidance remains too generic.",
        ],
        3: [
            f"{perspective}, I gave a neutral score because the direction is valid but important implementation details are still underspecified. At this stage, teams could adopt inconsistent evidence standards when reporting compliance.",
            f"{perspective}, this standard is promising, yet I remain neutral until scope and evidence expectations are defined more clearly. The requirement is not weak, but it is currently too open to interpretation for high-stakes evaluation.",
        ],
        2: [
            f"{perspective}, I rated this item low because the requirement is difficult to operationalize and may create uneven interpretation. In practice, this could lead to inconsistent review outcomes and weak accountability.",
            f"{perspective}, this standard currently feels too ambiguous for dependable enforcement, so I assigned a lower score. The wording does not define measurable thresholds that teams can verify under routine audit conditions.",
        ],
        1: [
            f"{perspective}, I gave the lowest score because this requirement is not actionable enough for safe deployment decisions. Without explicit compliance boundaries, the item may undermine rather than improve governance quality.",
            f"{perspective}, I cannot support this item in its current form because it lacks clear boundaries and measurable compliance criteria. The risk of subjective interpretation is high, especially in multi-site or cross-functional review settings.",
        ],
    }
    suggestion_map = {
        5: [
            "Please preserve this requirement and add one concise implementation example so teams can adopt it quickly. A short evidence checklist would further improve consistency during periodic review.",
            "Please keep this criterion and include a lightweight audit checklist to reinforce consistent execution. It would also help to include one scenario showing how to document compliance in day-to-day operations.",
        ],
        4: [
            "Please refine one key term and add one measurable success indicator to reduce reviewer variance. Clarifying required versus optional evidence would make implementation smoother.",
            "Please provide one sector-specific use case so this standard can be interpreted more consistently across teams. A clear boundary condition would reduce disagreement on borderline submissions.",
        ],
        3: [
            "Please clarify scope boundaries and define mandatory versus optional evidence in one sentence each. This change would make cross-team scoring more comparable.",
            "Please add one practical threshold and one example of acceptable documentation to improve implementation clarity. A short decision tree could further support consistent reviewer judgment.",
        ],
        2: [
            "Please narrow this requirement and add explicit decision rules so it can be applied without subjective interpretation. At minimum, specify one measurable threshold and one required evidence artifact.",
            "Please rewrite this item with concrete compliance steps and at least one auditable minimum criterion. The current wording should be split into distinct obligations to avoid ambiguity.",
        ],
        1: [
            "Please substantially redesign this standard by adding clear scope, measurable obligations, and a realistic enforcement path. As written, it is too broad for reliable scoring in a formal Delphi process.",
            "Please replace broad wording with specific, testable conditions before this requirement is used in formal evaluation. Until then, this item risks generating inconsistent judgments and weak governance signals.",
        ],
    }
    reason = _normalize_to_single_sentence(rng.choice(reason_map.get(score, reason_map[3])))
    suggestion = _normalize_to_single_sentence(rng.choice(suggestion_map.get(score, suggestion_map[3])))
    return reason, suggestion


def generate_simulated_expert_submissions(df_items, n_experts=10, round_dir=ROUND1_DIR, prefix='round1'):
    personas = ['Strict', 'Balanced', 'Pragmatic']
    created_files = []
    for idx in range(int(n_experts)):
        profile = personas[idx % len(personas)]
        expert_name = f"SimExpert_{idx+1:02d}_{profile}"
        email = f"sim.expert{idx+1:02d}@example.org"
        rows = []
        for _, row in df_items.iterrows():
            item_id = row.get('item_id', '')
            item_text = row.get('item_text', '')
            score = _simulate_score_by_profile(profile)
            reason, suggestion = _simulate_reason_and_suggestion(item_text, score, profile, expert_name, item_id)
            rows.append({
                'item_id': item_id,
                'item_text': item_text,
                'score': score,
                'reason': reason,
                'suggestion': suggestion,
            })
        df_res = pd.DataFrame(rows)
        path = save_responses(expert_name, email, df_res, round_dir=round_dir, prefix=prefix)
        created_files.append(path)
    return created_files


def generate_feedback_report(consensus_df, agg_df, out_name='feedback_report.csv', anonymous=False):
    if consensus_df is None or agg_df is None:
        return None
    report = consensus_df.copy()
    report['support_pct'] = (report['support_pct'] * 100).round(1)
    # aggregate per-item summarized reasons
    if anonymous:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_anonymous_themes(d, 'reason'), include_groups=False).reset_index()
    else:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _summarize_reasons(d), include_groups=False).reset_index()
    reason_summary = reason_summary.rename(columns={0: 'reason_summary'})
    report = report.merge(reason_summary, on=['item_id', 'item_text'], how='left')
    cols = ['item_id', 'item_text', 'agreement_level', 'n', 'support_pct', 'mean', 'median', 'iqr', 'reason_summary']
    for c in cols:
        if c not in report.columns:
            report[c] = ''
    out_path = _round2_output_path(out_name)
    report[cols].to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def generate_feedback_doc(consensus_df, agg_df, out_name='feedback_report.doc', anonymous=False):
    if consensus_df is None or agg_df is None:
        return None
    report = consensus_df.copy()
    report['support_pct'] = (report['support_pct'] * 100).round(1)
    if anonymous:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_anonymous_themes(d, 'reason'), include_groups=False).reset_index()
    else:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_expert_field(d, 'reason', include_score=True), include_groups=False).reset_index()
    reason_summary = reason_summary.rename(columns={0: 'reason_summary'})
    report = report.merge(reason_summary, on=['item_id', 'item_text'], how='left')
    if 'suggestion' in agg_df.columns:
        if anonymous:
            suggestion_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_anonymous_themes(d, 'suggestion'), include_groups=False).reset_index()
        else:
            suggestion_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_expert_field(d, 'suggestion', include_score=False), include_groups=False).reset_index()
        suggestion_summary = suggestion_summary.rename(columns={0: 'suggestion_summary'})
        report = report.merge(suggestion_summary, on=['item_id', 'item_text'], how='left')
    else:
        report['suggestion_summary'] = ''

    lines = []
    lines.append('Delphi Feedback Report')
    lines.append('Generated: ' + datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ'))
    lines.append('')
    for _, row in report.iterrows():
        lines.append(f"Item {row['item_id']}: {row['item_text']}")
        lines.append(f"  Consensus level: {row.get('agreement_level','')}")
        lines.append(f"  Support: {row.get('support_pct','')}%")
        lines.append(f"  Mean: {row.get('mean','')}  Median: {row.get('median','')}  IQR: {row.get('iqr','')}")
        reason_summary = row.get('reason_summary', '')
        if pd.isna(reason_summary):
            reason_summary = ''
        suggestion_summary = row.get('suggestion_summary', '')
        if pd.isna(suggestion_summary):
            suggestion_summary = ''
        lines.append('  Expert reasons:')
        if reason_summary:
            for part in str(reason_summary).split(' | '):
                lines.append(f"    - {part}")
        else:
            lines.append('    - No reason provided.')
        lines.append('  Expert suggestions:')
        if suggestion_summary:
            for part in str(suggestion_summary).split(' | '):
                lines.append(f"    - {part}")
        else:
            lines.append('    - No suggestion provided.')
        lines.append('')
    out_path = _round2_output_path(out_name)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return out_path


def generate_feedback_html(consensus_df, agg_df, out_name='feedback_report.html', anonymous=False):
    if consensus_df is None or agg_df is None:
        return None
    report = consensus_df.copy()
    report['support_pct'] = (report['support_pct'] * 100).round(1)
    if anonymous:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_anonymous_themes(d, 'reason'), include_groups=False).reset_index()
    else:
        reason_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_expert_field(d, 'reason', include_score=True), include_groups=False).reset_index()
    reason_summary = reason_summary.rename(columns={0: 'reason_summary'})
    report = report.merge(reason_summary, on=['item_id', 'item_text'], how='left')

    if 'suggestion' in agg_df.columns:
        if anonymous:
            suggestion_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_anonymous_themes(d, 'suggestion'), include_groups=False).reset_index()
        else:
            suggestion_summary = agg_df.groupby(['item_id', 'item_text']).apply(lambda d: _collect_expert_field(d, 'suggestion', include_score=False), include_groups=False).reset_index()
        suggestion_summary = suggestion_summary.rename(columns={0: 'suggestion_summary'})
        report = report.merge(suggestion_summary, on=['item_id', 'item_text'], how='left')
    else:
        report['suggestion_summary'] = ''

    generated_at = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ')
    rows = []
    for _, row in report.iterrows():
        reason = '' if pd.isna(row.get('reason_summary', '')) else str(row.get('reason_summary', ''))
        suggestion = '' if pd.isna(row.get('suggestion_summary', '')) else str(row.get('suggestion_summary', ''))
        rows.append(f"""
        <article class=\"item\">
            <h3>Item {html.escape(str(row.get('item_id', '')))}</h3>
            <p class=\"item-text\">{html.escape(str(row.get('item_text', '')))}</p>
            <p><strong>Agreement:</strong> {html.escape(str(row.get('agreement_level', '')))}</p>
            <p><strong>Support:</strong> {html.escape(str(row.get('support_pct', '')))}% | <strong>Mean:</strong> {html.escape(str(row.get('mean', '')))} | <strong>Median:</strong> {html.escape(str(row.get('median', '')))} | <strong>IQR:</strong> {html.escape(str(row.get('iqr', '')))}</p>
            <p><strong>Expert reasons:</strong> {html.escape(reason) if reason else 'No reason provided.'}</p>
            <p><strong>Expert suggestions:</strong> {html.escape(suggestion) if suggestion else 'No suggestion provided.'}</p>
        </article>
        """)

    html_text = f"""<!doctype html>
<html lang=\"en\">
<head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>Delphi Feedback Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 24px; color: #1f2937; background: #f8fafc; }}
        h1 {{ margin-bottom: 0; }}
        .meta {{ color: #475569; margin-top: 6px; margin-bottom: 20px; }}
        .item {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }}
        .item h3 {{ margin: 0 0 6px 0; }}
        .item-text {{ margin-top: 0; color: #0f172a; }}
        p {{ margin: 6px 0; line-height: 1.45; }}
    </style>
</head>
<body>
    <h1>Delphi Feedback Report</h1>
    <div class=\"meta\">Generated at {generated_at}</div>
    {''.join(rows)}
</body>
</html>
"""

    out_path = _round2_output_path(out_name)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html_text)
    return out_path


def generate_final_report_doc(consensus_df, agg_df, out_name='final_report.doc', anonymous=False):
    if consensus_df is None or agg_df is None:
        return None
    report = consensus_df.copy()
    report['support_pct'] = (report['support_pct'] * 100).round(1)
    if anonymous:
        score_details = agg_df.groupby(['item_id', 'item_text']).apply(
            lambda d: _score_distribution_text(d), include_groups=False
        ).reset_index().rename(columns={0: 'score_details'})
    else:
        score_details = agg_df.groupby(['item_id', 'item_text']).apply(
            lambda d: ' | '.join(
                d.apply(lambda r: f"{str(r.get('expert_name', 'Expert')).strip() or 'Expert'}: {int(r['score']) if pd.notnull(r.get('score')) else ''}", axis=1).tolist()
            ), include_groups=False
        ).reset_index().rename(columns={0: 'score_details'})
    report = report.merge(score_details, on=['item_id', 'item_text'], how='left')
    n_total = len(report)
    n_consensus = int((report['agreement_level'] == 'Consensus').sum())
    n_partial = int((report['agreement_level'] == 'Partial consensus').sum())
    n_disagreement = int((report['agreement_level'] == 'Disagreement').sum())

    lines = []
    lines.append('Delphi Final Report')
    lines.append('Generated: ' + datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ'))
    lines.append('')
    lines.append(f'Total items: {n_total}')
    lines.append(f'Consensus: {n_consensus}')
    lines.append(f'Partial consensus: {n_partial}')
    lines.append(f'Disagreement: {n_disagreement}')
    lines.append('')
    for _, row in report.iterrows():
        lines.append(f"Item {row['item_id']}: {row['item_text']}")
        lines.append(f"  Agreement: {row.get('agreement_level', '')}")
        lines.append(f"  Support: {row.get('support_pct', '')}%")
        lines.append(f"  Mean: {row.get('mean', '')}  Median: {row.get('median', '')}  IQR: {row.get('iqr', '')}")
        if anonymous:
            lines.append(f"  Score distribution (1..5): {row.get('score_details', '')}")
        else:
            lines.append(f"  Expert scores: {row.get('score_details', '')}")
        lines.append('')
    out_path = _round2_output_path(out_name)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return out_path


def generate_expert_suggestions_doc(agg_df, out_name='expert_suggestions_response.doc', anonymous=False):
    if agg_df is None:
        return None
    field_name = 'suggestion' if 'suggestion' in agg_df.columns else ('reason' if 'reason' in agg_df.columns else None)
    if field_name is None:
        return None
    lines = []
    lines.append('Expert Suggestions Response Report')
    lines.append('Generated: ' + datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ'))
    if field_name == 'reason':
        lines.append('Note: This report uses expert reasons as proxy suggestions because no suggestion column was provided.')
    if anonymous:
        lines.append('Note: Anonymous mode enabled. Individual expert identities are hidden.')
    lines.append('')
    grouped = agg_df.groupby(['item_id', 'item_text'])
    for (item_id, item_text), group in grouped:
        lines.append(f"Item {item_id}: {item_text}")
        if anonymous:
            idx_counter = 0
            for _, row in group.iterrows():
                score = int(row['score']) if pd.notnull(row.get('score')) else ''
                reason = _normalize_to_single_sentence(row.get('reason', ''))
                suggestion = _normalize_to_single_sentence(row.get(field_name, ''))
                if reason or suggestion:
                    idx_counter += 1
                    lines.append(f"  - Comment {idx_counter} (score {score})")
                    if reason:
                        lines.append(f"    Reason: {reason}")
                    if suggestion:
                        lines.append(f"    Suggestion: {suggestion}")
        else:
            for _, row in group.iterrows():
                expert_name = str(row.get('expert_name', 'Expert')).strip() or 'Expert'
                score = int(row['score']) if pd.notnull(row.get('score')) else ''
                reason = _normalize_to_single_sentence(row.get('reason', ''))
                suggestion = _normalize_to_single_sentence(row.get(field_name, ''))
                if reason or suggestion:
                    lines.append(f"  - {expert_name} (score {score})")
                    if reason:
                        lines.append(f"    Reason: {reason}")
                    if suggestion:
                        lines.append(f"    Suggestion: {suggestion}")
        lines.append('')
    out_path = _round2_output_path(out_name)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return out_path


def render_round2_survey(pending_items, previous_round_agg=None, previous_round_label='Round 1'):
    st.header("Round 2 Survey")
    st.markdown("This survey collects expert reassessment for items that did not reach strong consensus in Round 1.")
    st.markdown("Please rate each item again on a scale of 1-5, explain your reasoning in one complete English sentence, and provide one actionable English suggestion.")

    if pending_items is None or pending_items.empty:
        st.info("No Round 2 questionnaire has been generated yet. Please wait for the Round 1 administrator to generate the next-round items.")
        return

    with st.form("round2_form", clear_on_submit=False):
        expert_name = st.text_input("Expert Name (required)")
        email = st.text_input("Email Address (required)")
        st.write(f"Round 2 items: {len(pending_items)}")
        responses = []
        for idx, row in pending_items.iterrows():
            item_id = row.get('item_id', idx)
            item_text = row.get('item_text', '')
            agreement_level = row.get('agreement_level', '')
            support_pct = row.get('support_pct', '')
            st.markdown(f"**{idx+1}. {item_text}**")

            prev_group = None
            score_count_text = ''
            if previous_round_agg is not None and not previous_round_agg.empty:
                item_id_key = str(item_id).strip()
                mask = previous_round_agg['item_id'].astype(str).str.strip() == item_id_key
                prev_group = previous_round_agg[mask].copy()
                if prev_group.empty and item_text:
                    text_mask = previous_round_agg['item_text'].astype(str).str.strip() == str(item_text).strip()
                    prev_group = previous_round_agg[text_mask].copy()
                if prev_group is not None and not prev_group.empty:
                    score_series = pd.to_numeric(prev_group.get('score'), errors='coerce').dropna().astype(int)
                    score_counts = Counter(score_series.tolist())
                    score_count_text = ', '.join([f"{s}={int(score_counts.get(s, 0))}" for s in [1, 2, 3, 4, 5]])

            if score_count_text:
                st.write(f"Round 1 result: {agreement_level} ({support_pct}%) | Score counts: {score_count_text}")
            else:
                st.write(f"Round 1 result: {agreement_level} ({support_pct}%)")

            with st.expander(f"View {previous_round_label} feedback for this criterion"):
                if prev_group is None or prev_group.empty:
                    st.caption(f"No {previous_round_label} feedback available for this criterion yet.")
                else:
                    n_prev = len(prev_group)
                    score_series = pd.to_numeric(prev_group.get('score'), errors='coerce').dropna().astype(int)
                    dist_text = _score_distribution_text(prev_group)
                    mean_prev = round(float(score_series.mean()), 2) if not score_series.empty else ''
                    median_prev = round(float(score_series.median()), 2) if not score_series.empty else ''
                    iqr_prev = round(float(score_series.quantile(0.75) - score_series.quantile(0.25)), 2) if not score_series.empty else ''
                    st.markdown(
                        f"**{previous_round_label} summary:** n={n_prev}, mean={mean_prev}, median={median_prev}, IQR={iqr_prev}"
                    )
                    if dist_text:
                        st.caption(f"Score distribution (1..5): {dist_text}")

                    reason_summary = _collect_anonymous_themes(prev_group, 'reason', max_items=5)
                    suggestion_field = 'suggestion' if 'suggestion' in prev_group.columns else 'reason'
                    suggestion_summary = _collect_anonymous_themes(prev_group, suggestion_field, max_items=5)

                    st.markdown("**Top anonymous reasons from previous round:**")
                    st.write(reason_summary or 'No reason provided.')
                    st.markdown("**Top anonymous suggestions from previous round:**")
                    st.write(suggestion_summary or 'No suggestion provided.')

                    preview = prev_group.copy()
                    preview['reason'] = preview['reason'].apply(_normalize_to_single_sentence) if 'reason' in preview.columns else ''
                    if 'suggestion' in preview.columns:
                        preview['suggestion'] = preview['suggestion'].apply(_normalize_to_single_sentence)
                    preview_cols = [c for c in ['score', 'reason', 'suggestion'] if c in preview.columns]
                    if preview_cols:
                        st.markdown("**Anonymous comment list:**")
                        st.dataframe(preview[preview_cols].reset_index(drop=True), use_container_width=True)

            cols = st.columns([1, 3])
            with cols[0]:
                score = st.radio("Rating", options=[1, 2, 3, 4, 5], key=f"r2_score_{idx}", horizontal=True)
            with cols[1]:
                reason = st.text_area("Please explain your rating in one complete English sentence (required)", key=f"r2_reason_{idx}", height=80)
                suggestion = st.text_area("Please provide one actionable English suggestion for this standard (required)", key=f"r2_suggestion_{idx}", height=80)
            responses.append({
                "item_id": item_id,
                "item_text": item_text,
                "score": score,
                "reason": reason,
                "suggestion": suggestion,
            })

        submitted = st.form_submit_button("Submit Round 2 Survey")
        if submitted:
            expert_name_clean = str(expert_name).strip()
            email_clean = str(email).strip()
            if not expert_name_clean:
                st.error("Please enter your name before submitting.")
            elif not email_clean:
                st.error("Please enter your email address before submitting.")
            else:
                df_res = pd.DataFrame(responses)
                missing = df_res['reason'].apply(lambda x: str(x).strip() == "").sum()
                invalid = df_res['reason'].apply(lambda x: not _is_complete_sentence(x)).sum()
                missing_suggestion = df_res['suggestion'].apply(lambda x: str(x).strip() == "").sum()
                invalid_suggestion = df_res['suggestion'].apply(lambda x: not _is_complete_sentence(x)).sum()
                if missing > 0:
                    st.error(f"{missing} items are missing explanations. Please complete all fields before submitting.")
                elif invalid > 0:
                    st.error(f"{invalid} explanation entries are not complete English sentences. Please end each sentence with . ! or ?.")
                elif missing_suggestion > 0:
                    st.error(f"{missing_suggestion} items are missing actionable suggestions. Please provide one suggestion for every standard.")
                elif invalid_suggestion > 0:
                    st.error(f"{invalid_suggestion} suggestion entries are not complete English sentences. Please end each sentence with . ! or ?.")
                else:
                    path = save_round2_responses(expert_name_clean, email_clean, df_res)
                    st.success(f"Round 2 survey saved: {path}")
                    st.balloons()


def send_email_smtp(smtp_server, smtp_port, smtp_user, smtp_password, sender, recipient, subject, body, attachments=None, use_ssl=False):
    """Send an email with optional attachments. attachments is a list of tuples (filename, bytes, mimetype).
    Returns True on success, raises on failure."""
    msg = EmailMessage()
    msg['From'] = sender
    msg['To'] = recipient
    msg['Subject'] = subject
    msg.set_content(body)

    if attachments:
        for fname, data, mime in attachments:
            maintype, subtype = mime.split('/')
            msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=fname)

    if use_ssl or int(smtp_port) == 465:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(smtp_server, int(smtp_port), context=context) as server:
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(smtp_server, int(smtp_port)) as server:
            server.ehlo()
            try:
                server.starttls(context=ssl.create_default_context())
                server.ehlo()
            except Exception:
                pass
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
            server.send_message(msg)
    return True


def send_email_with_retries(smtp_server, smtp_port, smtp_user, smtp_password, sender, recipient, subject, body, attachments=None, use_ssl=False, retries=3, delay=2):
    """Send with basic retry/backoff and return (success, error_message)"""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            send_email_smtp(smtp_server, smtp_port, smtp_user, smtp_password, sender, recipient, subject, body, attachments=attachments, use_ssl=use_ssl)
            return True, None
        except Exception as e:
            last_err = str(e)
            time.sleep(delay * attempt)
    return False, last_err


def write_env_file(values, path='.env'):
    """Write key=value pairs to a local .env file with restrictive permissions (owner read/write).
    Warning: storing secrets on disk has risks; prefer environment variables or Streamlit secrets for production."""
    lines = []
    for k, v in values.items():
        lines.append(f"{k}={v}")
    data = "\n".join(lines) + "\n"
    with open(path, 'w', encoding='utf-8') as f:
        f.write(data)
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def log_email_result(recipient, status, error_msg=None, log_path=None):
    if log_path is None:
        log_path = _round2_output_path('email_send_log.csv')
    header = False
    if not os.path.exists(log_path):
        header = True
    ts = datetime.utcnow().isoformat() + 'Z'
    line = {'timestamp': ts, 'recipient': recipient, 'status': status, 'error': error_msg}
    df = pd.DataFrame([line])
    df.to_csv(log_path, mode='a', header=header, index=False, encoding='utf-8-sig')


def main():
    st.set_page_config(page_title="Delphi Expert Survey", layout="wide")
    ensure_dirs()

    st.title("Delphi Expert Survey")
    st.markdown("Please rate the following 53 standards on a scale of 1-5 (1 = strongly disagree, 2 = somewhat disagree, 3 = neutral, 4 = somewhat agree, 5 = strongly agree), explain your reasoning in one complete English sentence, and provide one actionable English suggestion for each standard. This survey is non-anonymous; your name is required for record-keeping.")

    st.sidebar.header("Settings")
    uploaded = st.sidebar.file_uploader("Upload CSV/Excel with items (optional, defaults to Copy of Delphi_analysis_v4.xlsx)", type=['csv', 'xlsx', 'xls'])
    expert_name = st.sidebar.text_input("Expert Name (required)")
    email = st.sidebar.text_input("Email Address (required)")
    expert_name_clean = str(expert_name).strip()
    email_clean = str(email).strip()

    df_items = load_items(uploaded)
    if df_items is None:
        return

    if uploaded is not None:
        saved = persist_items_cache(df_items)
        if saved:
            st.sidebar.success("Baseline item cache updated locally. Future launches will use local cache first.")

    total_items = len(df_items)
    st.sidebar.write(f"Total items: {total_items}")
    if total_items != EXPECTED_ITEM_COUNT:
        st.sidebar.warning(
            f"Loaded {total_items} items. Expected {EXPECTED_ITEM_COUNT} standards. "
            "Please upload the canonical Delphi item file once to refresh the local baseline cache."
        )
    else:
        st.sidebar.success(f"Loaded {EXPECTED_ITEM_COUNT} standards. You can proceed with scoring.")

    metadata, current_round, next_round, pending_items = get_round_status()
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Delphi round status**")
    st.sidebar.write(f"Current active round: {current_round}")
    st.sidebar.write(f"Next planned round: {next_round}")
    if pending_items is not None and not pending_items.empty:
        st.sidebar.success(f"Round {next_round} questionnaire is ready with {len(pending_items)} items.")
    else:
        st.sidebar.info("No next-round questionnaire generated yet.")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Consensus definition**")
    st.sidebar.write(f"- Score {DEFAULT_SUPPORT_CUTOFF} or {DEFAULT_SUPPORT_CUTOFF+1} counts as support")
    st.sidebar.write(f"- Strong consensus if ≥ {int(DEFAULT_CONSENSUS_THRESHOLD*100)}% of experts support the item AND IQR ≤ {DEFAULT_IQR_THRESHOLD}")
    st.sidebar.write("- Partial consensus if 60-85% support or IQR above threshold")
    st.sidebar.write("- Disagreement if support < 60%")

    tab_labels = ["Survey Form"]
    if pending_items is not None and not pending_items.empty:
        tab_labels.append("Round 2 Survey")
    tab_labels.append("Admin Dashboard")
    tabs = st.tabs(tab_labels)
    tab_map = dict(zip(tab_labels, tabs))

    with tab_map["Survey Form"]:
        st.header("Survey Form")
        with st.form("survey_form", clear_on_submit=False):
            responses = []
            for idx, row in df_items.iterrows():
                item_id = row.get('item_id', idx)
                item_text = row.get('item_text', '')
                st.markdown(f"**{idx+1}. {item_text}**")
                cols = st.columns([1, 3])
                with cols[0]:
                    score = st.radio("Rating", options=[1, 2, 3, 4, 5], key=f"score_{idx}", horizontal=True)
                with cols[1]:
                    reason = st.text_area("Please explain your rating in one complete English sentence (required)", key=f"reason_{idx}", height=80)
                    suggestion = st.text_area("Please provide one actionable English suggestion for this standard (required)", key=f"suggestion_{idx}", height=80)
                responses.append({"item_id": item_id, "item_text": item_text, "score": score, "reason": reason, "suggestion": suggestion})

            submitted = st.form_submit_button("Submit Survey")

        if submitted:
            if not expert_name_clean:
                st.error("Please enter your name in the Settings panel before submitting.")
            elif not email_clean:
                st.error("Please enter your email address in the Settings panel before submitting.")
            else:
                df_res = pd.DataFrame(responses)
                # Validate reasons
                missing = df_res['reason'].apply(lambda x: str(x).strip() == "").sum()
                invalid = df_res['reason'].apply(lambda x: not _is_complete_sentence(x)).sum()
                missing_suggestion = df_res['suggestion'].apply(lambda x: str(x).strip() == "").sum()
                invalid_suggestion = df_res['suggestion'].apply(lambda x: not _is_complete_sentence(x)).sum()
                if missing > 0:
                    st.error(f"{missing} items are missing explanations. Please complete all fields before submitting.")
                elif invalid > 0:
                    st.error(f"{invalid} explanation entries are not complete English sentences. Please end each sentence with . ! or ?.")
                elif missing_suggestion > 0:
                    st.error(f"{missing_suggestion} items are missing actionable suggestions. Please provide one suggestion for every standard.")
                elif invalid_suggestion > 0:
                    st.error(f"{invalid_suggestion} suggestion entries are not complete English sentences. Please end each sentence with . ! or ?.")
                else:
                    path = save_responses(expert_name_clean, email_clean, df_res)
                    st.success(f"Survey saved: {path}")
                    st.balloons()

    if "Round 2 Survey" in tab_map:
        with tab_map["Round 2 Survey"]:
            prev_round_agg = aggregate_responses(round_dir=ROUND1_DIR, prefix='round1_')
            render_round2_survey(
                pending_items,
                previous_round_agg=prev_round_agg,
                previous_round_label='Round 1'
            )

    with tab_map["Admin Dashboard"]:
        st.header("Admin Dashboard")
        st.markdown("View and export all expert responses and summary statistics.")
        anonymous_mode = True
        st.info("Anonymity policy is enforced: all exported feedback/comments reports hide individual identities to avoid authority bias in Delphi results.")

        st.subheader("Simulate Expert Suggestions (English)")
        sim_n = st.number_input("Number of simulated experts", min_value=1, max_value=50, value=10, step=1)
        if st.button("Generate Simulated Expert Submissions"):
            with st.spinner("Generating simulated expert suggestions..."):
                created = generate_simulated_expert_submissions(df_items, n_experts=int(sim_n), round_dir=ROUND1_DIR, prefix='round1')
                st.success(f"Generated {len(created)} simulated expert submissions.")
                st.rerun()

        st.markdown("---")
        agg = aggregate_responses()
        has_agg = agg is not None and not agg.empty

        st.subheader("Admin Quick Actions")
        st.caption(f"Round 2 output directory: {ROUND2_RUNTIME_DIR}")
        qa1, qa2, qa3, qa4 = st.columns(4)
        with qa1:
            quick_build_dashboard = st.button(
                "Build / Refresh Consensus Dashboard (Quick)",
                key='quick_build_consensus_dashboard',
                disabled=not has_agg
            )
        with qa2:
            quick_generate_all = st.button(
                "Generate All Workflow Outputs Now (Quick)",
                key='quick_generate_all_outputs_now',
                disabled=not has_agg
            )
        with qa3:
            quick_calculate_next = st.button(
                "Calculate Consensus & Generate Next Round (Quick)",
                key='quick_calculate_next_round',
                disabled=not has_agg
            )
        with qa4:
            quick_generate_zip = st.button(
                "Generate Anonymous ZIP Bundle (Quick)",
                key='quick_generate_anonymous_zip',
                disabled=not has_agg
            )
        if not has_agg:
            st.info("Quick actions for consensus/report generation will unlock after at least one response file exists.")

        if agg is None:
            st.info("No expert responses received yet.")
        else:
            st.subheader("Participating Experts")
            participants = sorted(agg['expert_name'].dropna().unique().tolist())
            st.write(f"Total submissions: {len(agg['expert_name'].dropna().unique())} experts")
            st.write(participants)

            st.markdown("---")

            st.subheader("Raw Responses")
            st.dataframe(agg.head(200))

            if 'suggestion' in agg.columns:
                st.subheader("Collected Suggestions By Standard")
                suggestion_report_df, suggestion_report_path = generate_suggestion_collection_report(agg, anonymous=bool(anonymous_mode))
                if suggestion_report_df is not None:
                    st.dataframe(suggestion_report_df.head(200))
                if suggestion_report_path and os.path.exists(suggestion_report_path):
                    with open(suggestion_report_path, 'rb') as f:
                        suggestion_bytes = f.read()
                    st.download_button(
                        "Download Suggestions By Standard (CSV)",
                        data=suggestion_bytes,
                        file_name=os.path.basename(suggestion_report_path),
                        mime='text/csv'
                    )

            st.subheader("Suggestion Theme Clusters (Auto 3-5 Key Themes)")
            col_theme1, col_theme2 = st.columns(2)
            with col_theme1:
                min_themes = st.number_input("Minimum themes", min_value=1, max_value=10, value=3, key='min_themes')
            with col_theme2:
                max_themes = st.number_input("Maximum themes", min_value=1, max_value=10, value=5, key='max_themes')
            if st.button("Generate Suggestion Theme Clusters", key='generate_theme_clusters'):
                with st.spinner("Clustering suggestions into key themes..."):
                    theme_df, theme_path = generate_suggestion_theme_cluster_report(
                        agg,
                        out_name='suggestion_theme_clusters.csv',
                        min_themes=int(min_themes),
                        max_themes=int(max_themes)
                    )
                    if theme_df is not None and not theme_df.empty:
                        st.dataframe(theme_df)
                    if theme_path and os.path.exists(theme_path):
                        with open(theme_path, 'rb') as f:
                            theme_bytes = f.read()
                        st.download_button(
                            "Download Suggestion Theme Clusters (CSV)",
                            data=theme_bytes,
                            file_name=os.path.basename(theme_path),
                            mime='text/csv',
                            key='download_theme_clusters_csv'
                        )

            round2_agg = aggregate_responses(round_dir=ROUND2_DIR, prefix='round2_')
            if round2_agg is not None:
                st.markdown("---")
                st.subheader("Round 2 Raw Responses")
                st.dataframe(round2_agg.head(200))
                round2_stats = compute_stats(round2_agg)
                st.subheader("Round 2 Summary by Item")
                st.dataframe(round2_stats)

            stats = compute_stats(agg)
            st.subheader("Summary by Item")
            st.dataframe(stats)

            csv = agg.to_csv(index=False, encoding='utf-8-sig')
            st.download_button("Download All Responses (CSV)", data=csv, file_name="all_responses.csv", mime='text/csv')

            stats_csv = stats.to_csv(index=False, encoding='utf-8-sig')
            st.download_button("Download Summary Statistics (CSV)", data=stats_csv, file_name="summary_stats.csv", mime='text/csv')

            st.markdown("---")
            st.subheader("Generate Next Round")
            col1, col2, col3 = st.columns(3)
            with col1:
                support_cutoff = st.number_input("Support Score Threshold (minimum score to count as support)", min_value=1, max_value=5, value=DEFAULT_SUPPORT_CUTOFF)
            with col2:
                consensus_threshold = st.slider("Consensus Threshold (fraction)", min_value=0.5, max_value=1.0, value=DEFAULT_CONSENSUS_THRESHOLD, step=0.01)
            with col3:
                iqr_threshold = st.number_input("IQR Threshold (max IQR to count as consensus)", min_value=0.0, max_value=4.0, value=DEFAULT_IQR_THRESHOLD, step=0.1)
            compute_kendall = st.checkbox("Compute Kendall's W (complete matrix required)", value=False)
            st.caption("Anonymous report mode is locked ON.")
            col_target1, col_target2 = st.columns(2)
            with col_target1:
                target_min = st.number_input("Target minimum finalized items", min_value=1, max_value=53, value=30)
            with col_target2:
                target_max = st.number_input("Target maximum finalized items", min_value=1, max_value=53, value=35)
            # warn if fewer than expected experts
            expected_n = 30
            actual_n = len(agg['expert_name'].dropna().unique())
            if actual_n < expected_n:
                st.warning(f"Currently received {actual_n} expert submissions (expected {expected_n}). It is recommended to collect all 30 responses before determining final consensus.")

            st.markdown("---")
            st.subheader("Consensus Scoring Dashboard")
            if st.button("Build / Refresh Consensus Dashboard", key='build_consensus_dashboard') or quick_build_dashboard:
                dashboard_consensus = compute_consensus_from_agg(
                    agg,
                    support_cutoff=int(support_cutoff),
                    consensus_threshold=float(consensus_threshold),
                    iqr_threshold=float(iqr_threshold),
                    compute_kendall=bool(compute_kendall)
                )
                st.session_state['consensus_dashboard_df'] = dashboard_consensus

            dashboard_df = st.session_state.get('consensus_dashboard_df')
            if dashboard_df is not None and not dashboard_df.empty:
                show_df = dashboard_df.copy()
                show_df['support_pct'] = (show_df['support_pct'] * 100).round(1)

                order = ['Consensus', 'Partial consensus', 'Disagreement']
                counts = show_df['agreement_level'].value_counts().reindex(order).fillna(0).astype(int)

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Consensus", int(counts.get('Consensus', 0)))
                with m2:
                    st.metric("Partial consensus", int(counts.get('Partial consensus', 0)))
                with m3:
                    st.metric("Disagreement", int(counts.get('Disagreement', 0)))

                st.bar_chart(counts)

                view_filter = st.selectbox(
                    "Filter by agreement category",
                    ["All", "Consensus", "Partial consensus", "Disagreement"],
                    key='consensus_filter'
                )
                if view_filter != "All":
                    show_df = show_df[show_df['agreement_level'] == view_filter].copy()

                display_cols = [
                    'item_id', 'item_text', 'agreement_level', 'n',
                    'support_pct', 'mean', 'median', 'iqr'
                ]
                for c in display_cols:
                    if c not in show_df.columns:
                        show_df[c] = ''

                color_map = {
                    'Consensus': '#e8f5e9',
                    'Partial consensus': '#fff8e1',
                    'Disagreement': '#ffebee',
                }

                def _row_style(row):
                    bg = color_map.get(row.get('agreement_level', ''), '')
                    return [f'background-color: {bg}'] * len(row)

                st.dataframe(
                    show_df[display_cols].style.apply(_row_style, axis=1),
                    use_container_width=True
                )

                export_df = dashboard_df.copy()
                export_df['support_pct'] = (export_df['support_pct'] * 100).round(1)
                dashboard_csv = export_df[display_cols].to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    "Download Consensus Dashboard Table (CSV)",
                    data=dashboard_csv,
                    file_name='consensus_dashboard_table.csv',
                    mime='text/csv',
                    key='download_consensus_dashboard_csv'
                )
            else:
                st.info("Click 'Build / Refresh Consensus Dashboard' to compute per-item scores and agreement categories.")

            st.markdown("---")
            st.subheader("Workflow Automation (One-Click)")
            if st.button("Generate All Workflow Outputs Now", key='generate_all_outputs_now') or quick_generate_all:
                with st.spinner("Generating next-round questionnaire and reports..."):
                    consensus_all = compute_consensus_from_agg(
                        agg,
                        support_cutoff=int(support_cutoff),
                        consensus_threshold=float(consensus_threshold),
                        iqr_threshold=float(iqr_threshold),
                        compute_kendall=bool(compute_kendall)
                    )
                    out_csv_all = generate_next_round_csv(consensus_all)
                    out_xlsx_all = generate_next_round_excel(consensus_all)
                    feedback_html_all = generate_feedback_html(consensus_all, agg, anonymous=bool(anonymous_mode))
                    final_doc_all = generate_final_report_doc(consensus_all, agg, anonymous=bool(anonymous_mode))
                    expert_doc_all = generate_expert_suggestions_doc(agg, anonymous=bool(anonymous_mode))
                    theme_df_all, theme_csv_all = generate_suggestion_theme_cluster_report(agg, out_name='suggestion_theme_clusters.csv', min_themes=int(min_themes), max_themes=int(max_themes))

                    guidance = get_finalization_guidance(consensus_all, target_min=int(target_min), target_max=int(target_max))
                    st.info(guidance.get('message', ''))
                    suggested_items = guidance.get('suggested_items', pd.DataFrame())
                    if suggested_items is not None and not suggested_items.empty:
                        st.dataframe(suggested_items[['item_id', 'item_text', 'agreement_level', 'support_pct', 'iqr']])

                    if out_csv_all and os.path.exists(out_csv_all):
                        with open(out_csv_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Next Round Questionnaire (CSV) - One Click", data=b, file_name=os.path.basename(out_csv_all), mime='text/csv', key='dl_oneclick_next_csv')
                    if out_xlsx_all and os.path.exists(out_xlsx_all):
                        with open(out_xlsx_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Next Round Questionnaire (Excel) - One Click", data=b, file_name=os.path.basename(out_xlsx_all), mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='dl_oneclick_next_xlsx')
                    if feedback_html_all and os.path.exists(feedback_html_all):
                        with open(feedback_html_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Feedback Report (HTML) - One Click", data=b, file_name=os.path.basename(feedback_html_all), mime='text/html', key='dl_oneclick_feedback_html')
                    if final_doc_all and os.path.exists(final_doc_all):
                        with open(final_doc_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Final Report (DOC) - One Click", data=b, file_name=os.path.basename(final_doc_all), mime='application/msword', key='dl_oneclick_final_doc')
                    if expert_doc_all and os.path.exists(expert_doc_all):
                        with open(expert_doc_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Expert Comments Report (DOC) - One Click", data=b, file_name=os.path.basename(expert_doc_all), mime='application/msword', key='dl_oneclick_expert_doc')
                    if theme_df_all is not None and not theme_df_all.empty:
                        st.dataframe(theme_df_all)
                    if theme_csv_all and os.path.exists(theme_csv_all):
                        with open(theme_csv_all, 'rb') as f:
                            b = f.read()
                        st.download_button("Download Suggestion Theme Clusters (CSV) - One Click", data=b, file_name=os.path.basename(theme_csv_all), mime='text/csv', key='dl_oneclick_theme_csv')

            if st.button("Generate Anonymous ZIP Bundle", key='generate_anonymous_zip_bundle') or quick_generate_zip:
                with st.spinner("Building anonymous export bundle..."):
                    consensus_zip = compute_consensus_from_agg(
                        agg,
                        support_cutoff=int(support_cutoff),
                        consensus_threshold=float(consensus_threshold),
                        iqr_threshold=float(iqr_threshold),
                        compute_kendall=bool(compute_kendall)
                    )
                    zip_path = generate_anonymous_export_zip(
                        consensus_zip,
                        agg,
                        target_min=int(target_min),
                        target_max=int(target_max),
                        out_name='anonymous_export_bundle.zip'
                    )
                    if zip_path and os.path.exists(zip_path):
                        st.success(f"Anonymous ZIP package generated: {zip_path}")
                        with open(zip_path, 'rb') as f:
                            zip_data = f.read()
                        st.download_button(
                            "Download Anonymous Export Bundle (ZIP)",
                            data=zip_data,
                            file_name=os.path.basename(zip_path),
                            mime='application/zip',
                            key='download_anonymous_zip_bundle'
                        )
                    else:
                        st.warning("Anonymous ZIP package could not be generated.")

            st.markdown("---")
            st.subheader("Feedback Report (Quick HTML Export)")
            latest_html_path = _round2_output_path('feedback_report.html')
            latest_final_doc_path = _round2_output_path('final_report.doc')
            latest_suggestion_doc_path = _round2_output_path('expert_suggestions_response.doc')
            if os.path.exists(latest_html_path):
                with open(latest_html_path, 'rb') as f:
                    latest_html_data = f.read()
                st.download_button(
                    "Download Latest Feedback Report (HTML)",
                    data=latest_html_data,
                    file_name=os.path.basename(latest_html_path),
                    mime='text/html',
                    key='download_latest_feedback_html'
                )
            if os.path.exists(latest_final_doc_path):
                with open(latest_final_doc_path, 'rb') as f:
                    latest_final_doc_data = f.read()
                st.download_button(
                    "Download Latest Final Report (DOC)",
                    data=latest_final_doc_data,
                    file_name=os.path.basename(latest_final_doc_path),
                    mime='application/msword',
                    key='download_latest_final_doc'
                )
            if os.path.exists(latest_suggestion_doc_path):
                with open(latest_suggestion_doc_path, 'rb') as f:
                    latest_suggestion_doc_data = f.read()
                st.download_button(
                    "Download Latest Expert Suggestions (DOC)",
                    data=latest_suggestion_doc_data,
                    file_name=os.path.basename(latest_suggestion_doc_path),
                    mime='application/msword',
                    key='download_latest_suggestion_doc'
                )
            if st.button("Generate Feedback Report (HTML) Now", key='generate_feedback_html_now'):
                with st.spinner("Generating HTML report..."):
                    consensus_now = compute_consensus_from_agg(
                        agg,
                        support_cutoff=int(support_cutoff),
                        consensus_threshold=float(consensus_threshold),
                        iqr_threshold=float(iqr_threshold),
                        compute_kendall=bool(compute_kendall)
                    )
                    html_now_path = generate_feedback_html(consensus_now, agg, anonymous=bool(anonymous_mode))
                    if html_now_path and os.path.exists(html_now_path):
                        st.success(f"HTML report generated: {html_now_path}")
                        with open(html_now_path, 'rb') as f:
                            html_now_data = f.read()
                        st.download_button(
                            "Download Feedback Report (HTML) - Just Generated",
                            data=html_now_data,
                            file_name=os.path.basename(html_now_path),
                            mime='text/html',
                            key='download_feedback_html_now'
                        )
                    else:
                        st.warning("HTML report could not be generated.")
            if st.button("Generate Final Report (DOC) Now", key='generate_final_doc_now'):
                with st.spinner("Generating final report DOC..."):
                    consensus_now = compute_consensus_from_agg(
                        agg,
                        support_cutoff=int(support_cutoff),
                        consensus_threshold=float(consensus_threshold),
                        iqr_threshold=float(iqr_threshold),
                        compute_kendall=bool(compute_kendall)
                    )
                    final_doc_now_path = generate_final_report_doc(consensus_now, agg, anonymous=bool(anonymous_mode))
                    if final_doc_now_path and os.path.exists(final_doc_now_path):
                        st.success(f"Final report generated: {final_doc_now_path}")
                        with open(final_doc_now_path, 'rb') as f:
                            final_doc_now_data = f.read()
                        st.download_button(
                            "Download Final Report (DOC) - Just Generated",
                            data=final_doc_now_data,
                            file_name=os.path.basename(final_doc_now_path),
                            mime='application/msword',
                            key='download_final_doc_now'
                        )
                    else:
                        st.warning("Final report DOC could not be generated.")
            if st.button("Generate Expert Suggestions (DOC) Now", key='generate_suggestion_doc_now'):
                with st.spinner("Generating expert suggestions DOC..."):
                    suggestion_doc_now_path = generate_expert_suggestions_doc(agg, anonymous=bool(anonymous_mode))
                    if suggestion_doc_now_path and os.path.exists(suggestion_doc_now_path):
                        st.success(f"Expert suggestions report generated: {suggestion_doc_now_path}")
                        with open(suggestion_doc_now_path, 'rb') as f:
                            suggestion_doc_now_data = f.read()
                        st.download_button(
                            "Download Expert Suggestions (DOC) - Just Generated",
                            data=suggestion_doc_now_data,
                            file_name=os.path.basename(suggestion_doc_now_path),
                            mime='application/msword',
                            key='download_suggestion_doc_now'
                        )
                    else:
                        st.warning("Expert suggestions DOC could not be generated.")

            if st.button("Calculate Consensus & Generate Next Round") or quick_calculate_next:
                with st.spinner("Calculating..."):
                    consensus_df = compute_consensus_from_agg(agg, support_cutoff=int(support_cutoff), consensus_threshold=float(consensus_threshold), iqr_threshold=float(iqr_threshold), compute_kendall=bool(compute_kendall))
                    consensus_df_display = consensus_df.copy()
                    consensus_df_display['support_pct'] = (consensus_df_display['support_pct'] * 100).round(1)
                    st.subheader("Consensus Results")
                    st.dataframe(consensus_df_display)

                    # show Kendall's W if available
                    kendall_w = getattr(consensus_df, 'attrs', {}).get('kendall_w', None)
                    if kendall_w is not None:
                        st.write(f"Kendall's W (items x raters): {round(kendall_w,3)}")

                    n_total = len(consensus_df)
                    n_consensus = int((consensus_df['agreement_level'] == 'Consensus').sum())
                    n_partial = int((consensus_df['agreement_level'] == 'Partial consensus').sum())
                    n_disagreement = int((consensus_df['agreement_level'] == 'Disagreement').sum())
                    remaining = n_total - n_consensus

                    st.write(f"Consensus reached: {n_consensus} / {n_total} items")
                    st.write(f"Partial consensus: {n_partial} items")
                    st.write(f"Disagreement: {n_disagreement} items")
                    st.write(f"Items to carry into next round: {remaining}")

                    guidance = get_finalization_guidance(consensus_df, target_min=int(target_min), target_max=int(target_max))
                    st.info(guidance.get('message', ''))
                    suggested_items = guidance.get('suggested_items', pd.DataFrame())
                    if suggested_items is not None and not suggested_items.empty:
                        st.subheader("Suggested Borderline Items To Review")
                        st.dataframe(suggested_items[['item_id', 'item_text', 'agreement_level', 'support_pct', 'iqr']])

                    if n_consensus >= 30 and n_consensus <= 35:
                        st.success("Finalization target reached: 30-35 consensus items have been identified.")
                    elif n_consensus > 35:
                        st.info("More than 35 items have reached consensus — you can consider tightening the consensus threshold or reviewing borderline items.")
                    else:
                        st.info("Finalize by continuing Delphi rounds until 30-35 items reach strong consensus.")

                    out_path = generate_next_round_csv(consensus_df)
                    out_xlsx_path = generate_next_round_excel(consensus_df)
                    finalized_path = save_finalized_items(consensus_df)
                    feedback_report_path = generate_feedback_report(consensus_df, agg, anonymous=bool(anonymous_mode))
                    if out_path:
                        metadata['last_generated_at'] = datetime.utcnow().isoformat() + 'Z'
                        metadata['support_cutoff'] = int(support_cutoff)
                        metadata['consensus_threshold'] = float(consensus_threshold)
                        metadata['last_round_items'] = n_total
                        metadata['finalized_count'] = n_consensus
                        metadata['carryover_count'] = remaining
                        metadata['current_round'] = current_round + 1
                        save_round_metadata(metadata)
                    else:
                        metadata['last_generated_at'] = datetime.utcnow().isoformat() + 'Z'
                        metadata['support_cutoff'] = int(support_cutoff)
                        metadata['consensus_threshold'] = float(consensus_threshold)
                        metadata['last_round_items'] = n_total
                        metadata['finalized_count'] = n_consensus
                        metadata['carryover_count'] = remaining
                        save_round_metadata(metadata)
                    if finalized_path:
                        st.info(f"Finalized consensus items saved: {finalized_path}")
                        with open(finalized_path, 'rb') as f:
                            finalized_data = f.read()
                        st.download_button("Download Finalized Consensus Items (CSV)", data=finalized_data, file_name=os.path.basename(finalized_path), mime='text/csv')

                    if out_path:
                        st.success(f"Next round questionnaire generated: {out_path}")
                        with open(out_path, 'rb') as f:
                            data = f.read()
                        st.download_button("Download Next Round Questionnaire (CSV)", data=data, file_name=os.path.basename(out_path), mime='text/csv')
                        if out_xlsx_path and os.path.exists(out_xlsx_path):
                            with open(out_xlsx_path, 'rb') as f:
                                xlsx_data = f.read()
                            st.download_button("Download Next Round Questionnaire (Excel)", data=xlsx_data, file_name=os.path.basename(out_xlsx_path), mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
                    else:
                        st.info("All items have reached consensus. No next round needed.")

                    feedback_doc_path = generate_feedback_doc(consensus_df, agg, anonymous=bool(anonymous_mode))
                    feedback_html_path = generate_feedback_html(consensus_df, agg, anonymous=bool(anonymous_mode))
                    final_report_doc_path = generate_final_report_doc(consensus_df, agg, anonymous=bool(anonymous_mode))
                    suggestion_doc_path = generate_expert_suggestions_doc(agg, anonymous=bool(anonymous_mode))
                    if feedback_report_path:
                        st.success(f"Feedback report generated: {feedback_report_path}")
                        with open(feedback_report_path, 'rb') as f:
                            report_data = f.read()
                        st.download_button("Download Feedback Report (CSV)", data=report_data, file_name=os.path.basename(feedback_report_path), mime='text/csv')
                    else:
                        st.warning("Feedback report could not be generated.")

                    if feedback_doc_path:
                        st.success(f"Word-friendly report generated: {feedback_doc_path}")
                        with open(feedback_doc_path, 'rb') as f:
                            doc_data = f.read()
                        st.download_button("Download Feedback Report (DOC)", data=doc_data, file_name=os.path.basename(feedback_doc_path), mime='application/msword')

                    if feedback_html_path:
                        st.success(f"HTML report generated: {feedback_html_path}")
                        with open(feedback_html_path, 'rb') as f:
                            html_data = f.read()
                        st.download_button("Download Feedback Report (HTML)", data=html_data, file_name=os.path.basename(feedback_html_path), mime='text/html')
                    if final_report_doc_path:
                        st.success(f"Final report generated: {final_report_doc_path}")
                        with open(final_report_doc_path, 'rb') as f:
                            final_doc_data = f.read()
                        st.download_button("Download Final Report (DOC)", data=final_doc_data, file_name=os.path.basename(final_report_doc_path), mime='application/msword')
                    if suggestion_doc_path:
                        st.success(f"Expert suggestions report generated: {suggestion_doc_path}")
                        with open(suggestion_doc_path, 'rb') as f:
                            suggestion_doc_data = f.read()
                        st.download_button("Download Expert Suggestions (DOC)", data=suggestion_doc_data, file_name=os.path.basename(suggestion_doc_path), mime='application/msword')

            st.markdown("---")
            st.subheader("Email Results To Participants")
            st.markdown("Use SMTP to email each participant their submission and aggregated feedback. Provide SMTP settings below.")
            with st.form("email_form"):
                smtp_server = st.text_input("SMTP server (e.g. smtp.gmail.com)")
                smtp_port = st.text_input("SMTP port (e.g. 587 or 465)")
                smtp_user = st.text_input("SMTP username")
                smtp_password = st.text_input("SMTP password", type="password")
                email_from = st.text_input("From email address")
                email_subject = st.text_input("Email subject", value="Delphi Survey Results and Feedback")
                save_env = st.checkbox("Save SMTP settings to local .env file (local only)")
                use_ssl = st.checkbox("Use SSL (port 465)", value=False)
                send_preview = st.checkbox("Send a single preview email to admin only", value=False)
                submitted_email_form = st.form_submit_button("Send Emails")

            if submitted_email_form:
                if not smtp_server or not smtp_port or not email_from:
                    st.error("Please fill SMTP server, port and From address.")
                else:
                    # fallback to environment variables if fields left blank
                    smtp_server = smtp_server or os.environ.get('SMTP_SERVER')
                    smtp_port = smtp_port or os.environ.get('SMTP_PORT')
                    smtp_user = smtp_user or os.environ.get('SMTP_USER')
                    smtp_password = smtp_password or os.environ.get('SMTP_PASSWORD')
                    email_from = email_from or os.environ.get('EMAIL_FROM')

                    # optionally save to .env
                    if save_env:
                        try:
                            write_env_file({
                                'SMTP_SERVER': smtp_server or '',
                                'SMTP_PORT': smtp_port or '',
                                'SMTP_USER': smtp_user or '',
                                'SMTP_PASSWORD': smtp_password or '',
                                'EMAIL_FROM': email_from or ''
                            }, path='.env')
                            st.success('SMTP settings saved to .env (permissions restricted where possible).')
                        except Exception as e:
                            st.warning(f'Could not save .env: {e}')

                    with st.spinner("Preparing emails..."):
                        consensus_df = compute_consensus_from_agg(agg, support_cutoff=int(support_cutoff), consensus_threshold=float(consensus_threshold))
                        # aggregate per-participant submissions
                        participants = agg['email'].dropna().unique().tolist()
                        failures = []
                        successes = []
                        # build aggregated CSV for next round to attach
                        next_round_path = generate_next_round_csv(consensus_df, out_name='next_round_items.csv')
                        next_round_bytes = None
                        if next_round_path:
                            with open(next_round_path, 'rb') as f:
                                next_round_bytes = f.read()
                        next_round_xlsx_path = generate_next_round_excel(consensus_df, out_name='next_round_items.xlsx')
                        next_round_xlsx_bytes = None
                        if next_round_xlsx_path:
                            with open(next_round_xlsx_path, 'rb') as f:
                                next_round_xlsx_bytes = f.read()
                        feedback_report_path = generate_feedback_report(consensus_df, agg, out_name='feedback_report.csv', anonymous=bool(anonymous_mode))
                        feedback_report_bytes = None
                        if feedback_report_path:
                            with open(feedback_report_path, 'rb') as f:
                                feedback_report_bytes = f.read()
                        feedback_doc_path = generate_feedback_doc(consensus_df, agg, out_name='feedback_report.doc', anonymous=bool(anonymous_mode))
                        feedback_doc_bytes = None
                        if feedback_doc_path:
                            with open(feedback_doc_path, 'rb') as f:
                                feedback_doc_bytes = f.read()
                        feedback_html_path = generate_feedback_html(consensus_df, agg, out_name='feedback_report.html', anonymous=bool(anonymous_mode))
                        feedback_html_bytes = None
                        if feedback_html_path:
                            with open(feedback_html_path, 'rb') as f:
                                feedback_html_bytes = f.read()
                        final_report_doc_path = generate_final_report_doc(consensus_df, agg, out_name='final_report.doc', anonymous=bool(anonymous_mode))
                        final_report_doc_bytes = None
                        if final_report_doc_path:
                            with open(final_report_doc_path, 'rb') as f:
                                final_report_doc_bytes = f.read()
                        suggestion_doc_path = generate_expert_suggestions_doc(agg, out_name='expert_suggestions_response.doc', anonymous=bool(anonymous_mode))
                        suggestion_doc_bytes = None
                        if suggestion_doc_path:
                            with open(suggestion_doc_path, 'rb') as f:
                                suggestion_doc_bytes = f.read()

                        email_re = re.compile(r"[^@]+@[^@]+\.[^@]+")
                        for recipient in participants:
                            their_df = agg[agg['email'] == recipient].copy()
                            if their_df.empty:
                                continue
                            # basic email validation
                            target = recipient
                            if not email_re.match(str(recipient)):
                                failures.append((recipient, 'invalid email'))
                                log_email_result(recipient, 'failed', 'invalid email')
                                continue
                            try:
                                # build body: include their submission and brief aggregated stats
                                body_lines = []
                                body_lines.append(f"Dear participant ({their_df['expert_name'].iloc[0] if not their_df['expert_name'].isnull().all() else recipient}),")
                                body_lines.append("")
                                body_lines.append("Thank you for participating in the Delphi survey. Below is a copy of your submission:")
                                body_lines.append("")
                                for _, r in their_df.iterrows():
                                    body_lines.append(f"- {r.get('item_text','')}: {int(r['score']) if pd.notnull(r['score']) else ''} -- Reason: {r.get('reason','')}")
                                    if 'suggestion' in their_df.columns:
                                        body_lines.append(f"  Suggestion: {r.get('suggestion','')}")
                                body_lines.append("")
                                body_lines.append("Aggregated results (per item):")
                                body_lines.append("")
                                for _, row in consensus_df.iterrows():
                                    body_lines.append(f"- {row['item_text']}: support {round(row['support_pct']*100,1)}% | mean {row['mean']} | median {row['median']}")
                                body = "\n".join(body_lines)

                                attachments = []
                                # attach participant's submission as CSV
                                buf = io.StringIO()
                                their_df.to_csv(buf, index=False)
                                attachments.append(("your_submission.csv", buf.getvalue().encode('utf-8-sig'), 'text/csv'))
                                # attach next round CSV if exists
                                if next_round_bytes:
                                    attachments.append((os.path.basename(next_round_path), next_round_bytes, 'text/csv'))
                                if next_round_xlsx_bytes:
                                    attachments.append((os.path.basename(next_round_xlsx_path), next_round_xlsx_bytes, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'))
                                # attach feedback report CSV if exists
                                if feedback_report_bytes:
                                    attachments.append((os.path.basename(feedback_report_path), feedback_report_bytes, 'text/csv'))
                                # attach feedback report DOC if exists
                                if feedback_doc_bytes:
                                    attachments.append((os.path.basename(feedback_doc_path), feedback_doc_bytes, 'application/msword'))
                                # attach feedback report HTML if exists
                                if feedback_html_bytes:
                                    attachments.append((os.path.basename(feedback_html_path), feedback_html_bytes, 'text/html'))
                                if final_report_doc_bytes:
                                    attachments.append((os.path.basename(final_report_doc_path), final_report_doc_bytes, 'application/msword'))
                                if suggestion_doc_bytes:
                                    attachments.append((os.path.basename(suggestion_doc_path), suggestion_doc_bytes, 'application/msword'))

                                send_target = email_from if send_preview else target
                                ok, err = send_email_with_retries(smtp_server, smtp_port, smtp_user, smtp_password, email_from, send_target, email_subject, body, attachments=attachments, use_ssl=use_ssl)
                                if ok:
                                    successes.append(recipient)
                                    log_email_result(recipient, 'sent', None)
                                else:
                                    failures.append((recipient, err))
                                    log_email_result(recipient, 'failed', err)
                                time.sleep(0.2)
                            except Exception as e:
                                failures.append((recipient, str(e)))
                                log_email_result(recipient, 'failed', str(e))

                        st.success(f"Emails sent: {len(successes)}")
                        if failures:
                            st.error(f"Failed to send to {len(failures)} recipients. See log for details.")
                            st.write(failures)


if __name__ == '__main__':
    main()
