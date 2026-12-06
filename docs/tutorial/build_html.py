"""Build index.html (a readable web page) from tutorial.md. Run from docs/tutorial."""
import re
import subprocess

body = subprocess.run(["pandoc", "-f", "markdown-implicit_figures", "-t", "html", "--mathjax", "--wrap=none", "tutorial.md"],
                      capture_output=True, text=True, check=True).stdout
# image paragraph followed by an italic caption paragraph -> <figure>
body = re.sub(r'<p><img ([^>]*)/?></p>\s*<p><em>(.*?)</em></p>',
              r'<figure><img \1 loading="lazy"><figcaption>\2</figcaption></figure>', body, flags=re.S)
title = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S).group(1)
CSS = """
/* VOICE: a patient explainer, like a long-read blog post
   IDEA: the figures are the argument; text walks the reader from one to the next
   PICTURE: the GIFs and plots themselves, set wide with captions under them
   COLOUR and TYPE: white page, near-black ink, the figures' blue as the one accent; Newsreader body, Inter headings
   LAYOUT: one 700px reading column, figures allowed to run to 900px */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#141414);--ink:light-dark(#1b1b1b,#ececec);--mute:light-dark(#5f5f5f,#a8a8a8);--acc:light-dark(#1f6fd1,#7db3f5);--rule:light-dark(#e6e6e6,#2c2c2c);--panel:light-dark(#f6f7f9,#1d1f22)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:19px/1.65 "Newsreader",Georgia,serif;overflow-x:clip}
main{max-width:700px;margin:0 auto;padding:clamp(28px,6vw,72px) max(5vw,18px) 80px}
h1,h2,h3{font-family:"Inter",system-ui,sans-serif;line-height:1.12;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(34px,6vw,48px);margin:0 0 .4em}
h1+p em{font-size:21px;color:var(--mute)}
h2{font-size:30px;margin:2.2em 0 .6em}
h3{font-size:22px;margin:1.8em 0 .4em}
hr{border:0;border-top:1px solid var(--rule);margin:2.5em 0}
a{color:var(--acc)}
blockquote{margin:1.3em 0;padding:.6em 1.1em;background:var(--panel);border-radius:6px;font-size:18px}
blockquote p{margin:.3em 0}
figure{margin:2em 0;width:min(900px,90vw);position:relative;left:50%;transform:translateX(-50%)}
figure img{display:block;max-width:100%;margin:0 auto;border-radius:4px;background:#fff}
figcaption{max-width:700px;margin:.7em auto 0;font-size:16px;line-height:1.5;color:var(--mute)}
table{border-collapse:collapse;margin:1.2em 0;font:16px/1.4 "Inter",system-ui,sans-serif;width:100%}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule)}
th{font-weight:600}
code{font-size:.85em;overflow-wrap:anywhere}
.math.display{display:block;overflow-x:auto;overflow-y:hidden;margin:1.2em 0}
ul,ol{padding-left:1.3em}li{margin:.3em 0}
@media(max-width:600px){body{font-size:17px}table{font-size:13px}}
"""
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet">
<style>{CSS}</style>
<script>window.MathJax = {{tex: {{tags: "none"}}, chtml: {{displayAlign: "center"}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script></head>
<body><main>
{body}
</main></body></html>
"""
open("index.html", "w").write(html)
print("wrote index.html")
