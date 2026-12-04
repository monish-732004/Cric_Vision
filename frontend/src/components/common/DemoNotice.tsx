import { AlertTriangle } from 'lucide-react';

export default function DemoNotice({ message = 'Showing simulated demo data — connect the API for live results.' }: { message?: string }) {
  return (
    <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-gold/5 border border-gold/20 text-gold text-xs">
      <AlertTriangle size={12} />
      <span>{message}</span>
    </div>
  );
}
