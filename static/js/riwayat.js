(function() {
  function fmtSec(s) {
    return String(Math.floor(s/3600)).padStart(2,'0') + ':' +
           String(Math.floor((s%3600)/60)).padStart(2,'0') + ':' +
           String(s%60).padStart(2,'0');
  }
  function tick() {
    var now = Math.floor(Date.now() / 1000);
    document.querySelectorAll('.live-timer').forEach(function(el) {
      el.textContent = fmtSec(Math.max(0, now - parseInt(el.dataset.start, 10)));
    });
  }
  tick(); setInterval(tick, 1000);
})();
