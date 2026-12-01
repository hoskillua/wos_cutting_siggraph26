// Page bootstrap: lazy-mounts each interactive figure (<div class="fig-stage" data-module="...">) when it nears
// the viewport, and starts/stops its animation loop as it enters/leaves view.
// Module contract (js/modules/<name>.js):
//   export async function mount(root) -> { start(), stop(), destroy?() }
//   - build everything inside `root`; never touch the rest of the page
//   - start() resumes animation/compute, stop() pauses it (called on visibility changes)

const mounted = new Map();

const io = new IntersectionObserver(entries => {
	for (const e of entries) {
		const el = e.target;
		if (e.isIntersecting) {
			if (!mounted.has(el)) {
				const p = import(`./modules/${el.dataset.module}.js`)
					.then(m => m.mount(el))
					.then(ctl => { el.classList.add('ready'); return ctl; })
					.catch(err => { console.error(err); el.classList.add('failed'); el.textContent = 'This figure could not start in your browser.'; });
				mounted.set(el, p);
			}
			el._visible = true;
			mounted.get(el).then(c => el._visible && c?.start?.());
		} else if (mounted.has(el)) {
			el._visible = false;
			mounted.get(el).then(c => !el._visible && c?.stop?.());
		}
	}
}, { rootMargin: '120px 0px' });

document.querySelectorAll('.fig-stage[data-module]').forEach(el => io.observe(el));

// BibTeX copy
const btn = document.getElementById('copy-bibtex'), code = document.getElementById('bibtex-code');
btn?.addEventListener('click', async () => {
	try { await navigator.clipboard.writeText(code.textContent || ''); btn.textContent = 'Copied'; }
	catch { btn.textContent = 'Press Ctrl+C'; }
	setTimeout(() => (btn.textContent = 'Copy BibTeX'), 1400);
});
