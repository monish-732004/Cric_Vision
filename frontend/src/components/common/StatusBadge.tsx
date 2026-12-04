type Status = 'complete' | 'processing' | 'pending' | 'failed';

const STYLES: Record<Status, string> = {
  complete:   'border-pitch/30 text-pitch   bg-pitch/5',
  processing: 'border-sky/30   text-sky     bg-sky/5   animate-pulse',
  pending:    'border-gold/30  text-gold    bg-gold/5',
  failed:     'border-ball/30  text-ball    bg-ball/5',
};

const LABELS: Record<Status, string> = {
  complete:   'Complete',
  processing: 'Processing',
  pending:    'Pending',
  failed:     'Failed',
};

export default function StatusBadge({ status }: { status: Status }) {
  return (
    <span className={`badge ${STYLES[status]}`}>
      {LABELS[status]}
    </span>
  );
}
