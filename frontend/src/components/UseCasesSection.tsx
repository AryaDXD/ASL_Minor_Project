import React from 'react';
import { Users, Hand, Sparkles } from 'lucide-react';

export const UseCasesSection: React.FC = () => {
  return (
    <section
      aria-label="Use Cases and Example Scenarios"
      data-testid="use-cases-section"
      className="w-full px-4 sm:px-6 lg:px-8 pb-10 mt-6"
    >
      <div className="bg-slate-900 rounded-xl border border-slate-800 p-6 shadow-xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Use Cases &amp; Example Scenarios
            </h2>
            <p className="text-sm font-normal text-slate-400 mt-1">
              Reference guide for who can use ASL Interpreter and how Fingerspelling, Vocabulary, and AI Interpretation work together.
            </p>
          </div>
          <span className="text-xs font-semibold px-2 py-1 rounded bg-indigo-950 text-indigo-300 border border-indigo-800">
            Reference Guide
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {/* Who Can Use It */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 space-y-2">
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-indigo-300 flex-shrink-0" />
              <h3 className="text-sm font-semibold text-slate-200">Who Can Use It</h3>
            </div>
            <ul className="text-xs text-slate-400 space-y-2 list-disc list-inside leading-relaxed">
              <li>
                <span className="text-slate-200 font-semibold">ASL Learners &amp; Students:</span> Practice A–Z fingerspelling (including dynamic J and Z) and 100 WLASL signs with live feedback.
              </li>
              <li>
                <span className="text-slate-200 font-semibold">Everyday Quick Communication:</span> Bridge short conversations between signers and non-signers using text and browser speech playback.
              </li>
              <li>
                <span className="text-slate-200 font-semibold">Privacy-First Environments:</span> Classrooms, clinics, or kiosks where raw webcam video must stay strictly on-device.
              </li>
            </ul>
          </div>

          {/* Fingerspelling Scenarios */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 space-y-2">
            <div className="flex items-center gap-2">
              <Hand className="w-4 h-4 text-cyan-400 flex-shrink-0" />
              <h3 className="text-sm font-semibold text-slate-200">Fingerspelling Scenarios</h3>
            </div>
            <ul className="text-xs text-slate-400 space-y-2 list-disc list-inside leading-relaxed">
              <li>
                <span className="text-slate-200 font-semibold">Names &amp; Places:</span> Sign proper nouns letter-by-letter (e.g. <span className="font-mono text-slate-300">A L E X</span> or <span className="font-mono text-slate-300">S A M</span>) and add them to the token stream.
              </li>
              <li>
                <span className="text-slate-200 font-semibold">Short Phrases:</span> Build words with Space/Add Word (e.g. <span className="font-mono text-slate-300">HELLO</span>, <span className="font-mono text-slate-300">HOW</span>, <span className="font-mono text-slate-300">ARE</span>, <span className="font-mono text-slate-300">YOU</span>).
              </li>
              <li>
                <span className="text-slate-200 font-semibold">Noise Rectification:</span> Minor CV slips like <span className="font-mono text-slate-300">AREE</span> or <span className="font-mono text-slate-300">YOUJ</span> are automatically rectified by the LLM.
              </li>
            </ul>
          </div>

          {/* Vocabulary + AI Scenarios */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 space-y-2 md:col-span-2 xl:col-span-1">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-emerald-400 flex-shrink-0" />
              <h3 className="text-sm font-semibold text-slate-200">Vocabulary &amp; Mixed Scenarios</h3>
            </div>
            <ul className="text-xs text-slate-400 space-y-2 list-disc list-inside leading-relaxed">
              <li>
                <span className="text-slate-200 font-semibold">Push-to-Sign Glosses:</span> Switch to Vocabulary mode to sign isolated WLASL100 words like <span className="font-mono text-slate-300">BOOK</span>, <span className="font-mono text-slate-300">DOCTOR</span>, <span className="font-mono text-slate-300">SCHOOL</span>, or <span className="font-mono text-slate-300">HELP</span>.
              </li>
              <li>
                <span className="text-slate-200 font-semibold">Mixed ASL Sentences:</span> Combine glosses and fingerspelled names (e.g. <span className="font-mono text-slate-300">[Gloss] MEET + [Fingerspell] SAM + [Gloss] SCHOOL</span>) → <span className="text-slate-200">&ldquo;Meet Sam at school.&rdquo;</span>
              </li>
            </ul>
          </div>
        </div>

        {/* Read-only Reference Example Text Field */}
        <div className="space-y-2">
          <label
            htmlFor="use-case-example-field"
            className="text-xs font-semibold uppercase tracking-wider text-slate-400 block"
          >
            Example Workflow Walkthrough (Reference)
          </label>
          <textarea
            id="use-case-example-field"
            readOnly
            rows={4}
            value={
              '1. Fingerspell or Push-to-Sign tokens into the Raw Recognized Tokens list:\n' +
              '   [Fingerspell] HELLO  +  [Fingerspell] HOW  +  [Fingerspell] AREE  +  [Fingerspell] YOUJ\n' +
              '   [Gloss] TOMORROW  +  [Gloss] MEET  +  [Fingerspell] SAM  +  [Gloss] DOCTOR\n' +
              '2. Click "Interpret with AI" → Rectified English: "Hello, how are you?" / "Tomorrow, meet Sam at the doctor."'
            }
            className="w-full rounded-lg bg-slate-950 border border-slate-800 p-4 text-xs font-mono text-slate-300 leading-relaxed resize-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          />
        </div>
      </div>
    </section>
  );
};
