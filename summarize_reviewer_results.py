import argparse
import csv
import json
import os


METRIC_COLUMNS = (
    'test_accuracy',
    'test_macro_f1',
    'test_macro_recall',
    'test_minority_class_recall',
    'server_training_time_sec',
    'server_aggregation_time_sec',
    'server_optimization_time_sec',
    'local_training_time_sec',
)


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _rows_from_payload(path, payload):
    if isinstance(payload, list):
        metrics = payload
    elif isinstance(payload, dict) and 'metrics' in payload:
        metrics = payload['metrics']
    else:
        metrics = [payload]

    rows = []
    for item in metrics:
        if not isinstance(item, dict):
            continue

        row = {
            'source_file': os.path.basename(path),
            'dataset': item.get('dataset', ''),
            'load': item.get('load', ''),
            'train_type': item.get('train_type', ''),
            'seed': item.get('seed', ''),
            'alpha': item.get('alpha', item.get('imf', '')),
            'loss_alpha': item.get('loss_alpha', ''),
            'beta': item.get('beta', ''),
            'num_clients': item.get('num_clients', ''),
            'num_of_feature': item.get('num_of_feature', ''),
            'server_lr': item.get('server_lr', ''),
            'ablation': item.get('ablation', ''),
            'robustness_scenario': item.get('robustness_scenario', ''),
            'client_fraction': item.get('client_fraction', ''),
            'local_epoch_jitter': item.get('local_epoch_jitter', ''),
            'label_noise_rate': item.get('label_noise_rate', ''),
            'feature_noise_std': item.get('feature_noise_std', ''),
            'adversarial_ratio': item.get('adversarial_ratio', ''),
        }
        for metric in METRIC_COLUMNS:
            row[metric] = item.get(metric, '')

        communication = item.get('communication_cost', {})
        row['download_MB'] = _bytes_to_mb(communication.get('download_bytes', ''))
        row['upload_model_MB'] = _bytes_to_mb(communication.get('upload_model_bytes', ''))
        row['upload_gradient_MB'] = _bytes_to_mb(communication.get('upload_gradient_bytes', ''))
        row['total_communication_MB'] = _bytes_to_mb(communication.get('total_bytes', ''))
        row['minority_class'] = item.get('minority_class', '')
        row['test_confusion_matrix'] = json.dumps(item.get('test_confusion_matrix', ''), ensure_ascii=False)
        row['client_class_counts'] = json.dumps(item.get('client_class_counts', ''), ensure_ascii=False)
        rows.append(row)
    return rows


def _bytes_to_mb(value):
    if value == '' or value is None:
        return ''
    try:
        return float(value) / (1024.0 * 1024.0)
    except (TypeError, ValueError):
        return ''


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_percent(value):
    if value == '' or value is None:
        return ''
    try:
        return '{:.2f}'.format(100.0 * float(value))
    except (TypeError, ValueError):
        return ''


def _print_compact_tables(rows):
    print('\nTable columns for main results:')
    print('source\tmethod\talpha\tclients\tscenario\tacc(%)\tmacro-F1(%)\tmacro-recall(%)\tminority-recall(%)\tserver-opt(s)\tcomm(MB)')
    for row in rows:
        print('{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}'.format(
            row['source_file'],
            row['train_type'],
            row['alpha'],
            row['num_clients'],
            row['robustness_scenario'] or row['ablation'],
            _format_percent(row['test_accuracy']),
            _format_percent(row['test_macro_f1']),
            _format_percent(row['test_macro_recall']),
            _format_percent(row['test_minority_class_recall']),
            row['server_optimization_time_sec'],
            row['total_communication_MB'],
        ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', type=str, default=os.path.join(os.path.dirname(__file__), 'result2'))
    parser.add_argument('--output_csv', type=str, default='reviewer_results_summary.csv')
    args = parser.parse_args()

    rows = []
    for name in sorted(os.listdir(args.result_dir)):
        if not name.endswith('.json'):
            continue
        path = os.path.join(args.result_dir, name)
        try:
            payload = _load_json(path)
        except json.JSONDecodeError:
            continue
        rows.extend(_rows_from_payload(path, payload))

    output_path = args.output_csv
    if not os.path.isabs(output_path):
        output_path = os.path.join(args.result_dir, output_path)
    _write_csv(output_path, rows)
    _print_compact_tables(rows)
    print('\nSaved CSV summary to:', output_path)


if __name__ == '__main__':
    main()
