#!/usr/bin/env python
"""
evaluate_agent.py – Run the Research Agent against the full sample question set
and generate a performance report.
"""
import sys
import time
from pathlib import Path

# Add core to path
sys.path.insert(0, str(Path(__file__).parent))

from agent.document_loader import load_sources
from agent.chunker import chunk_documents
from agent.retriever import VectorIndex
# extractive_answer will be imported dynamically in __main__

DEFAULT_SOURCES = [
    "sample_data/climate_report.txt",
    "sample_data/ai_progress.txt",
    "sample_data/space_exploration.txt",
    "sample_data/renewable_energy.txt",
    "sample_data/quantum_computing.txt",
    "sample_data/marine_biology.txt",
    "sample_data/electric_vehicles.txt",
    "sample_data/genomics.txt",
]

def main():
    print("🚀 Starting Batch Evaluation...")
    
    # 1. Load Sources
    docs = load_sources(DEFAULT_SOURCES)
    chunks = chunk_documents(docs)
    index = VectorIndex(chunks)
    
    # 2. Load Questions
    q_file = Path("sample_data/questions.txt")
    if not q_file.exists():
        print("Error: questions.txt not found.")
        return
        
    lines = q_file.read_text(encoding="utf-8").splitlines()
    questions = [l.strip() for l in lines if l.strip() and not l.startswith("#")]
    
    report = []
    report.append("# 📊 Research Agent Evaluation Report")
    report.append(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n## Summary")
    report.append(f"- **Total Questions**: {len(questions)}")
    report.append(f"- **Sources Indexed**: {len(docs)}")
    report.append(f"- **Total Chunks**: {len(chunks)}")
    report.append("\n---\n")
    
    start_time = time.time()
    
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] Researching: {q[:50]}...")
        
        # Search & Answer
        retrieved = index.search(q, top_k=5)
        result = extractive_answer(q, retrieved)
        
        report.append(f"### Q{i}: {q}")
        report.append(f"**Answer:**\n{result['answer']}")
        
        if result['citations']:
            report.append(f"\n**Citations**: {', '.join(result['citations'])}")
        
        report.append("\n---")
        
    duration = time.time() - start_time
    report.insert(5, f"- **Total Duration**: {duration:.2f} seconds")
    
    # Save Report
    Path("evaluation_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\n✅ Evaluation complete! Created 'evaluation_report.md'")

if __name__ == "__main__":
    # Workaround for the import from demo_offline
    # We'll just define extractive_answer here to be safe and avoid name collisions
    import importlib.util
    spec = importlib.util.spec_from_file_location("demo_offline", "demo_offline.py")
    demo_offline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_offline)
    extractive_answer = demo_offline.extractive_answer
    
    main()
