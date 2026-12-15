"""Recover public NAV evidence independently; never label it the original v0.1 CSV."""
import csv
import datetime as dt
import gzip
import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFICIAL = 'https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode=024574&SiteID=1'
SECONDARY = 'https://quote.cfi.cn/jjjz/177734/024574.html'
START, END = '2026-09-07', '2026-11-23'


def fetch(url, name):
    # curl uses the system trust store; Python's local CA store rejected this site.
    # No certificate checks are disabled.
    raw = subprocess.run(['curl', '-fLsS', '--max-time', '25', '-A', 'Mozilla/5.0', url], check=True, capture_output=True).stdout
    (ROOT / (name + '.html.gz')).write_bytes(gzip.compress(raw, mtime=0))
    try:
        html = raw.decode('utf-8')
    except (UnicodeError, LookupError):
        html = raw.decode('gb18030', errors='replace')
    pattern = r'<td[^>]*>\s*(\d{4}-\d{2}-\d{2})\s*</td>\s*<td[^>]*>\s*(\d+\.\d+)\s*</td>\s*<td[^>]*>\s*(\d+\.\d+)\s*</td>'
    rows = sorted(re.findall(pattern, html, flags=re.I))
    assert rows, f'No NAV rows parsed from {url}'
    return rows, {'url': url, 'sha256_raw': hashlib.sha256(raw).hexdigest(), 'raw_rows': len(rows), 'retrieved_utc': dt.datetime.now(dt.timezone.utc).isoformat()}


def save_csv(name, rows):
    with (ROOT / name).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'nav', 'cumulative_nav'])
        w.writerows(rows)


def run():
    source, metadata = fetch(OFFICIAL, 'official_nav_source')
    assert len({r[0] for r in source}) == len(source), 'Duplicate dates from official source'
    historical = [r for r in source if r[0] <= END]
    rows = [r for r in source if START <= r[0] <= END]
    save_csv('nav_official_full_to_20261123.csv', historical)
    save_csv('nav_reconstructed_50.csv', rows)
    expected = []
    d = dt.date.fromisoformat(START)
    while d <= dt.date.fromisoformat(END):
        if d.weekday() < 5 and d != dt.date(2026, 9, 25) and not dt.date(2026, 10, 1) <= d <= dt.date(2026, 10, 7):
            expected.append(d.isoformat())
        d += dt.timedelta(days=1)
    offsets = sorted({str(Fraction(a) - Fraction(v)) for _, v, a in rows})
    errors = []
    cross = {}
    try:
        second, source2 = fetch(SECONDARY, 'secondary_nav_source')
        target = {r[0]: r[1:] for r in rows}
        matched = [r for r in second if r[0] in target]
        mismatch = [r for r in matched if tuple(map(Fraction, r[1:])) != tuple(map(Fraction, target[r[0]]))]
        cross = {'source': source2, 'common_dates': len({r[0] for r in matched}), 'mismatches': mismatch, 'secondary_missing_dates': sorted(set(target)-{r[0] for r in matched})}
        save_csv('nav_secondary_overlap.csv', matched)
    except Exception as exc:
        errors.append(f'Secondary fetch: {type(exc).__name__}: {exc}')
    report = {
        'status': 'Independent official-source reconstruction; original zip, code, bounds.csv, README and original CSV unavailable in the local process.',
        'official': metadata, 'range': [rows[0][0], rows[-1][0]], 'rows': len(rows),
        'expected_exchange_days': len(expected), 'missing_days': sorted(set(expected)-{r[0] for r in rows}),
        'extra_days': sorted({r[0] for r in rows}-set(expected)),
        'unique_days': len({r[0] for r in rows}), 'positive_nav': all(Fraction(r[1]) > 0 for r in rows),
        'cumulative_minus_unit_exact': offsets, 'h1': len(rows)-1, 'h5': len(rows)-5,
        'full_history_for_separate_pseudo_oos': [historical[0][0], historical[-1][0], len(historical)],
        'cross_check': cross, 'errors': errors,
        'calendar': 'https://www.sse.com.cn/disclosure/dealinstruc/closed/',
        'dividend_notice': 'https://pdf.dfcfw.com/pdf/H2_AN202602111819867060_1.pdf',
        'dividend_secondary': 'https://fundf10.eastmoney.com/fhsp_024574.html',
    }
    (ROOT / '01_data_results.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert report['rows'] == report['unique_days'] == report['expected_exchange_days'] == 50
    assert not report['missing_days'] and not report['extra_days'] and report['positive_nav']
    assert offsets == ['87/10000']


if __name__ == '__main__':
    run()
