import { ENGINES, PRACTICE_AREAS, useAppStore } from "../store/useAppStore";
import { ApiStatus } from "./ApiStatus";
import { SegmentedControl } from "./SegmentedControl";

export function TopBar() {
  const { practiceArea, engine, setPracticeArea, setEngine } = useAppStore();
  return (
    <header className="border-b-2 border-accent-600 bg-neutral-900 text-white">
      <div className="mx-auto flex max-w-screen-2xl flex-wrap items-center justify-between gap-x-8 gap-y-3 px-6 py-3">
        <div className="flex items-center gap-3">
          <span aria-hidden className="h-7 w-1.5 rounded-sm bg-accent-600" />
          <h1 className="text-lg font-semibold tracking-tight">Multi-RAG Benchmark – PwC India Advisory</h1>
        </div>
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
          <SegmentedControl label="Practice area" value={practiceArea} options={PRACTICE_AREAS} onChange={setPracticeArea} />
          <SegmentedControl label="Engine" value={engine} options={ENGINES} onChange={setEngine} />
          <ApiStatus />
        </div>
      </div>
    </header>
  );
}
