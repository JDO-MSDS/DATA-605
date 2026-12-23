// Usage: node assets/make_pdf.js input.html output.pdf
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [inp, out] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(inp), { waitUntil: 'load' });
  // wait for MathJax (v2) to finish typesetting, if the page uses it
  await page.waitForFunction(() => !window.MathJax || (MathJax.Hub && MathJax.Hub.queue &&
      MathJax.Hub.queue.pending === 0 && !MathJax.Hub.queue.running), null, { timeout: 60000 }).catch(() => {});
  await page.waitForTimeout(1500);
  await page.pdf({ path: out, format: 'Letter', printBackground: true,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#888">QuickDash Delivery Services · DATA 605 Final Project · <span class="pageNumber"></span>/<span class="totalPages"></span></div>',
    margin: { top: '12mm', bottom: '15mm', left: '11mm', right: '11mm' } });
  await browser.close();
})();
