"""Compare only the ClickHouse catalog to the last admission audit. No model or source data reads."""
import csv
import json
import sys

from audit import D, aux, credentials, db, minute, query, second, stream


def baseline(name):
    with (D / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        row, = csv.DictReader(f)
    return {k: int(v) for k, v in row.items()}


def check(since, auth):
    arc, extra = baseline('archive'), baseline('additional')
    expected = {(db, minute): arc['minute_rows'], (db, second): arc['second_rows']}
    for suffix, field in [('', 'input_rows'), ('_sec', 'seconds'), ('_min', 'minutes'), ('_hour', 'hours')]:
        expected[db, stream + suffix] = extra[field]
    if len(expected) != extra['nonempty_series_tables']:
        raise ValueError('Reference catalog needs review')
    cond = f"database IN ('{db}','{aux}')"
    def records(sql):
        return [json.loads(x) for x in query(sql + ' FORMAT JSONEachRow', auth).splitlines()]
    def inventory():
        return {(s['database'], s['name']): s for s in records(
            f"""SELECT database,name,engine,total_rows,toUnixTimestamp(metadata_modification_time) AS changed
            FROM system.tables WHERE {cond}""")}
    current = inventory()
    if {k[0] for k in current} != {db, aux}:
        raise ValueError('Incomplete access to the two authorized catalogs')
    schema = {(s['database'],s['table']):s for s in records(f"""SELECT database,table,
        countIf(name IN ('timestamp','source_timestamp')) AS clocks,
        countIf(name IN ('P155','P155_mean','P262','P262_mean','P279','P279_mean')) AS core,
        countIf(match(name,'^P[0-9]+')) AS channels,
        countIf(name IN ('dataset_id','updated_at')) AS keys_present,
        countIf(name IN ('watermark','last_source_timestamp')) AS progress
        FROM system.columns WHERE {cond} GROUP BY database,table""")}
    cols = {k for k,s in schema.items() if int(s['clocks']) and int(s['core'])}
    cursors = {k for k,s in schema.items() if k[0] == aux and int(s['progress'])
               and int(s['keys_present'])==2 and int(s['channels'])==0 and int(s['clocks'])==0}
    parts = {(s['database'],s['table']):s for s in records(f"""SELECT database,table,
        sum(rows) AS n, countIf(toUnixTimestamp(modification_time)>={since}) AS recent
        FROM system.parts WHERE active AND {cond} GROUP BY database,table""")}
    changed = {k for k,s in current.items() if int(s['changed']) >= since}
    empty_progress = {k for k in changed & cursors if k not in parts and current[k]['total_rows'] is not None
                      and int(current[k]['total_rows'])==0}
    missing = set(expected) - (set(current) & set(parts) & cols)
    unknown = sum(1 for s in current.values() if s['total_rows'] is None)
    nonempty = {k for k,s in current.items() if int(s['total_rows'] or 0)>0}
    others = (cols & nonempty) - set(expected)
    # Ignore the pre-existing one-row progress cursor only if it cannot carry sensor data.
    unexplained = {k for k in nonempty - set(expected)
                   if k not in cursors or int(current[k]['total_rows']) != 1}
    differences = [int(current[k]['total_rows'] or 0) - n for k,n in expected.items() if k in current]
    mismatched = sum(1 for k,s in current.items()
                     if int(parts.get(k,{}).get('n',0)) != int(s['total_rows'] or 0))
    recent = sum(int(s['recent']) for s in parts.values())
    signals = dict(missing_sources=len(missing), unknown_counts=unknown, changed_metadata=len(changed),
                   new_measurement_tables=len(others), other_nonempty_sources=len(unexplained),
                   absolute_row_change=sum(abs(i) for i in differences), recent_active_parts=recent,
                   inconsistent_row_counts=mismatched, unstable_catalog=int(current!=inventory()))
    stamp, = records('SELECT toUnixTimestamp(now()) AS tick')
    if not 0 < since < int(stamp['tick']):
        raise ValueError('Audit cut-off must precede observation')
    return dict(since_epoch=since, observed_epoch=int(stamp['tick']), catalog_tables=len(current),
                known_tables=len(expected), empty_progress_changes=len(empty_progress),
                status='review' if any(signals.values()) else 'no_change_observed',
                **signals)


if __name__ == '__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Pass the previously recorded cut-off in epoch seconds')
    result = check(int(sys.argv[1]), credentials())
    print(json.dumps(result,sort_keys=True))
    sys.exit(2 if result['status']=='review' else 0)
