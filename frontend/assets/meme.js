// AI-created cat photos are bundled locally. Captions are composed in-browser.
(() => {
  let version = 0;
  let ready = false;
  const byId = id => document.getElementById(id);
  function memeStyle(recommendation) {
    if (recommendation === 'Strong Fit') return {
      image: '/assets/cat-thumbs-up.png', caption: 'PAWS UP FOR THIS MATCH',
      alt: 'Orange cat giving a thumbs up for a strong job fit.',
    };
    if (recommendation === 'Weak Fit') return {
      image: '/assets/cat-thumbs-down.png', caption: 'NOT THE RIGHT ROLE... YET',
      alt: 'Orange cat giving a thumbs down for a weak match to this role.',
    };
    return {image: null, caption: 'THE JURY IS STILL MEOWT', alt: 'Possible fit: human review needed.'};
  }
  window.resetCandidateMeme = () => {
    version++;
    ready = false;
    byId('meme-download').disabled = true;
    byId('meme-canvas').hidden = true;
    byId('meme-status').textContent = '';
  };
  window.renderCandidateMeme = async report => {
    window.resetCandidateMeme();
    const current = version;
    const style = memeStyle(report.recommendation);
    const canvas = byId('meme-canvas');
    const context = canvas.getContext('2d');
    const name = report.candidate.name || 'This candidate';
    const score = Number(report.score_breakdown.composite_score);
    const caption = style.caption;
    byId('meme-status').textContent = 'Preparing the cat reaction…';
    try {
      if (!context) throw new Error('Canvas unavailable');
      const image = style.image ? await new Promise((resolve, reject) => {
        const photo = new Image();
        photo.onload = () => resolve(photo);
        photo.onerror = reject;
        photo.src = style.image;
      }) : null;
      if (current !== version) return;
      canvas.width = 900; canvas.height = 1020;
      context.fillStyle = '#f0f4eb'; context.fillRect(0, 0, 900, 1020);
      if (image) {
        context.drawImage(image, 0, 0, 900, 900);
      } else {
        context.fillStyle = '#21634d';
        context.textAlign = 'center';
        context.font = 'bold 180px system-ui, sans-serif';
        context.fillText('?', 450, 440);
        context.font = '32px system-ui, sans-serif';
        context.fillText('A closer look is needed', 450, 540);
      }
      context.fillStyle = 'rgba(255,255,255,0.94)';
      context.fillRect(0, 0, 900, 115);
      context.textAlign = 'center'; context.fillStyle = '#16362f';
      context.font = 'bold 41px system-ui, sans-serif';
      context.fillText(caption, 450, 72, 820);
      context.fillStyle = '#16362f'; context.fillRect(0, 900, 900, 120);
      context.fillStyle = '#ffffff'; context.font = 'bold 28px system-ui, sans-serif';
      context.fillText(`${name} · ${Number.isFinite(score) ? score : '—'}/100 · ${report.recommendation}`, 450, 950, 820);
      context.font = '18px system-ui, sans-serif';
      context.fillText('RecruitMind AI · Demo reaction, for human review', 450, 991, 820);
      canvas.setAttribute('aria-label', `${style.alt} ${name}. Score ${score} out of 100.`);
      canvas.hidden = false; ready = true;
      byId('meme-section').scrollIntoView({behavior: 'smooth', block: 'start'});
      byId('meme-download').disabled = false;
      byId('meme-status').textContent = style.image
        ? 'AI-created cat photo + a caption generated from this report.'
        : 'Possible fit: a neutral reaction while a human reviews the match.';
    } catch {
      if (current !== version) return;
      byId('meme-status').textContent = 'The meme could not load. Your candidate report is still available.';
    }
  };
  byId('meme-download').addEventListener('click', () => {
    if (!ready) return;
    byId('meme-canvas').toBlob(blob => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url; link.download = 'recruitmind-cat-reaction.png'; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  });
})();
