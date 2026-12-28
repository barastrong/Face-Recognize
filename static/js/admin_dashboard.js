  // Tanggal
  var d = new Date();
  var days   = ['Minggu','Senin','Selasa','Rabu','Kamis','Jumat','Sabtu'];
  var months = ['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des'];
  document.getElementById('tanggal-hari-ini').textContent =
    days[d.getDay()] + ', ' + d.getDate() + ' ' + months[d.getMonth()] + ' ' + d.getFullYear();

  // Live timer
  function fmtSec(s) {
    return String(Math.floor(s/3600)).padStart(2,'0') + ':' +
           String(Math.floor((s%3600)/60)).padStart(2,'0') + ':' +
           String(s%60).padStart(2,'0');
  }
  function tickDashboard() {
    var now = new Date();
    var nowSec = now.getHours()*3600 + now.getMinutes()*60 + now.getSeconds();
    document.querySelectorAll('.live-timer').forEach(function(el) {
      var parts = el.dataset.startStr.split(':');
      var diff = nowSec - (parseInt(parts[0])*3600 + parseInt(parts[1])*60 + parseInt(parts[2]));
      if (diff < 0) diff += 86400;
      el.textContent = fmtSec(diff);
    });
  }
  tickDashboard(); setInterval(tickDashboard, 1000);

  // Chart.js defaults
  Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
  Chart.defaults.font.size   = 12;
  Chart.defaults.color       = '#6b7280';

  // Grafik Kehadiran 7 Hari
  var labels  = window.CHART_DATA.labels;
  var dMasuk  = window.CHART_DATA.masuk;
  var dIzin   = window.CHART_DATA.izin;

  new Chart(document.getElementById('chartKehadiran'), {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Hadir',
          data: dMasuk,
          backgroundColor: 'rgba(79,70,229,.75)',
          borderRadius: 6,
          borderSkipped: false,
        },
        {
          label: 'Izin/Sakit',
          data: dIzin,
          backgroundColor: 'rgba(220,38,38,.55)',
          borderRadius: 6,
          borderSkipped: false,
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'top', labels: { boxWidth: 12, padding: 16 } },
        tooltip: { mode: 'index', intersect: false }
      },
      scales: {
        x: { grid: { display: false } },
        y: {
          beginAtZero: true,
          ticks: { stepSize: 1 },
          grid: { color: 'rgba(0,0,0,.06)' }
        }
      }
    }
  });

  // Donut Divisi
  var divLabels = window.CHART_DATA.divLabels;
  var divData   = window.CHART_DATA.divData;
  if (divLabels.length > 0) {
    var palette = ['#4f46e5','#16a34a','#d97706','#dc2626','#0891b2','#7c3aed','#db2777','#059669'];
    new Chart(document.getElementById('chartDivisi'), {
      type: 'doughnut',
      data: {
        labels: divLabels,
        datasets: [{
          data: divData,
          backgroundColor: palette.slice(0, divLabels.length),
          borderWidth: 2,
          borderColor: '#fff',
          hoverOffset: 6,
        }]
      },
      options: {
        responsive: true,
        cutout: '62%',
        plugins: {
          legend: { position: 'bottom', labels: { boxWidth: 11, padding: 12 } },
          tooltip: {
            callbacks: {
              label: ctx => ` ${ctx.label}: ${ctx.parsed} orang`
            }
          }
        }
      }
    });
  }

  // Ringkasan realtime (polling 30 detik)
  function refreshDashboardSummary() {
    fetch('/api/admin/dashboard-summary', { headers: { 'Accept': 'application/json' } })
      .then(function(r) { return r.ok ? r.json() : null; })
      .then(function(d) {
        if (!d) return;
        document.getElementById('metric-masuk').textContent  = d.hadir;
        document.getElementById('metric-pulang').textContent = d.pulang;
        document.getElementById('metric-belum').textContent  = Math.max(d.total - d.hadir, 0);
        document.getElementById('sum-terlambat').textContent = d.terlambat;
        document.getElementById('sum-izin').textContent      = d.izin;
        document.getElementById('dashboard-updated').textContent = d.timestamp;
      }).catch(function() {});
  }
  setInterval(refreshDashboardSummary, 30000);

  // Edit / Hapus Absensi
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
