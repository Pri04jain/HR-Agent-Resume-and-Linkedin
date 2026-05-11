"""
run_agent.py — CLI runner for the HR AI Agent

Usage:
    python run_agent.py --jd sample_data/jd_ml_engineer.txt \\
                        --resumes sample_data/ \\
                        --output outputs/ \\
                        --format html

Options:
    --jd      Path to job description text file
    --resumes Path to directory of resumes OR space-separated file paths
    --output  Output directory for reports
    --format  Report format: html | json | all (default: html)
    --model   LLM model (default:gemini-2.0-flash )
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich import print as rprint

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agents.hr_agent import HRAgent
from src.utils.report_generator import ReportGenerator

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(
        description="HR AI Agent — Evaluate and rank candidates against a Job Description"
    )
    parser.add_argument("--jd", required=True, help="Path to Job Description text file")
    parser.add_argument(
        "--resumes", required=True, nargs="+",
        help="Paths to resume files or a directory containing resumes"
    )
    parser.add_argument("--output", default="./outputs", help="Output directory")
    parser.add_argument("--format", default="html", choices=["html", "json", "all"],
                        help="Report format")
    parser.add_argument("--model", default="llama3-70b-8192",)
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Disable sentence-transformer embeddings (faster, slightly less accurate)")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def collect_resume_files(resume_args: list[str]) -> list[str]:
    """Collect resume files from paths/directories."""
    files = []
    supported_exts = {".pdf", ".docx", ".txt", ".json"}
    
    for arg in resume_args:
        path = Path(arg)
        if path.is_dir():
            for f in path.iterdir():
                if f.suffix.lower() in supported_exts:
                    files.append(str(f))
        elif path.exists() and path.suffix.lower() in supported_exts:
            files.append(str(path))
        else:
            console.print(f"[yellow]⚠️ Skipping: {arg} (not found or unsupported format)[/yellow]")
    
    return files


def print_results_table(report):
    """Print a rich formatted results table."""
    table = Table(
        title=f"📊 Shortlist Results — {report.job_title}",
        show_header=True,
        header_style="bold blue",
    )
    table.add_column("Rank", style="bold", width=6)
    table.add_column("Candidate", width=22)
    table.add_column("Score", justify="center", width=8)
    table.add_column("Decision", width=14)
    table.add_column("Skills", justify="center", width=7)
    table.add_column("Experience", justify="center", width=10)
    table.add_column("Education", justify="center", width=9)
    table.add_column("Portfolio", justify="center", width=9)
    table.add_column("Comms", justify="center", width=7)
    table.add_column("Summary", width=40)
    
    decision_colors = {
        "strong_hire": "green",
        "hire": "blue",
        "maybe": "yellow",
        "no_hire": "red",
    }
    
    for result in report.ranked_candidates:
        color = decision_colors.get(result.recommendation.decision, "white")
        table.add_row(
            f"#{result.rank}",
            result.candidate.full_name,
            f"[bold]{result.final_score:.1f}[/bold]",
            f"[{color}]{result.recommendation.decision.replace('_', ' ').upper()}[/{color}]",
            str(result.scores.skills_match.raw_score),
            str(result.scores.experience_relevance.raw_score),
            str(result.scores.education_certs.raw_score),
            str(result.scores.project_portfolio.raw_score),
            str(result.scores.communication_quality.raw_score),
            result.recommendation.summary[:60] + "...",
        )
    
    console.print(table)


def main():
    args = parse_args()
    
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)
    
    # Check API key
    if not os.getenv("GOOGLE_API_KEY"):
        console.print("[red]❌ GOOGLE_API_KEY not set. Add your Gemini API key in .env[/red]")
        sys.exit(1)
    
    # Collect files
    resume_files = collect_resume_files(args.resumes)
    
    if not resume_files:
        console.print("[red]❌ No resume files found.[/red]")
        sys.exit(1)
    
    console.print(Panel(
        f"[bold blue]HR AI Agent[/bold blue]\n"
        f"JD: {args.jd}\n"
        f"Resumes: {len(resume_files)} files\n"
        f"Model: {args.model}\n"
        f"Output: {args.output}",
        title="Starting Evaluation"
    ))
    
    # Run agent
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running HR Agent pipeline...", total=None)
        
        agent = HRAgent(
            model=args.model,
            enable_embeddings=not args.no_embeddings,
            output_dir=args.output,
        )
        
        try:
            report = agent.run(
                jd_file=args.jd,
                resume_files=resume_files,
            )
            progress.update(task, description="Generating reports...")
            
            # Generate outputs
            generator = ReportGenerator()
            outputs = generator.generate(report, args.output, format=args.format)
            
            progress.update(task, description="Done!")
        except Exception as e:
            progress.stop()
            console.print(f"[red]❌ Error: {e}[/red]")
            if args.verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    
    # Print results
    print_results_table(report)
    
    console.print(f"\n[green]✅ Reports generated:[/green]")
    for fmt, path in outputs.items():
        console.print(f"   {fmt.upper()}: {path}")
    
    console.print(f"\n[dim]Report ID: {report.report_id}[/dim]")


if __name__ == "__main__":
    main()
