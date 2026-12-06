import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = { title: "SENSEX Next-Day Read", description: "Daily SENSEX probabilities and their historical track record." };

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>
    <header><nav className="wrap flex items-center justify-between">
      <Link className="brand" href="/"><span aria-hidden="true" className="brandmark">∿</span> Stock AI Analyst</Link>
      <div className="flex gap-5"><Link href="/">Today’s Read</Link><Link href="/model">Model card</Link></div>
    </nav></header>
    <main className="wrap">{children}</main>
    <footer className="wrap">Educational project. Not investment advice.</footer>
  </body></html>;
}
