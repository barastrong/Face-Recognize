(function(){
  function fmtSec(s){
    return String(Math.floor(s/3600)).padStart(2,'0')+':'+
           String(Math.floor((s%3600)/60)).padStart(2,'0')+':'+
           String(s%60).padStart(2,'0');
  }
  function tick(){
    var now=Math.floor(Date.now()/1000);
    document.querySelectorAll('.live-timer').forEach(function(el){
      el.textContent=fmtSec(Math.max(0,now-parseInt(el.dataset.start,10)));
    });
  }
  tick(); setInterval(tick,1000);

  /* Quick date presets */
  window.setQuickRange = function(daysBack, monthMode){
    var today = new Date();
    var from = new Date(today);
    if (monthMode === 1) {
      from = new Date(today.getFullYear(), today.getMonth(), 1);
    } else {
      from.setDate(today.getDate() - daysBack);
    }
    function iso(d){
      var p = function(n){ return String(n).padStart(2,'0'); };
      return d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate());
    }
    var f = document.querySelector('input[name="dari"]');
    var t = document.querySelector('input[name="sampai"]');
    f.value = iso(from); t.value = iso(today);
    document.getElementById('filter-form').submit();
  };

  /* Edit / Hapus Absensi */
  document.addEventListener('click', function(e) {
    var btnEdit = e.target.closest('.btn-edit-absensi');
    if (btnEdit) {
      var d = btnEdit.dataset;
      document.getElementById('form-edit-absensi').action = '/admin/absensi/' + d.id + '/edit';
      document.getElementById('ea-back').value      = window.location.href;
      document.getElementById('ea-tanggal').value   = d.tgl;
      document.getElementById('ea-check-in').value  = d.ci;
      document.getElementById('ea-check-out').value = d.co || '';
      document.getElementById('ea-location').value  = d.loc || '';
      document.getElementById('ea-shift-id').value  = d.shiftId || '';
      document.getElementById('modal-edit-absensi').classList.add('show');
    }
    var btnHapus = e.target.closest('.btn-hapus-absensi');
    if (btnHapus) {
      var d = btnHapus.dataset;
      document.getElementById('form-hapus-absensi').action = '/admin/absensi/' + d.id + '/hapus';
      document.getElementById('ha-back').value = window.location.href;
      document.getElementById('hapus-absensi-msg').textContent =
        'Hapus absensi ' + d.nama + ' tanggal ' + d.tgl + '? Tindakan ini tidak bisa dibatalkan.';
      document.getElementById('modal-hapus-absensi').classList.add('show');
    }
  });
})();
