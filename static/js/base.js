      (function () {
        if (!document.getElementById('sidebar-absensi')) return;
        var userNip = document.body.dataset.nip || '';
        function loadSidebarAbsensi() {
          fetch('/api/absensi-hari-ini')
            .then(r => r.json())
            .then(data => {
              var el = document.getElementById('sidebar-absensi');
              if (!userNip) {
                el.innerHTML = '<div style="color:var(--amber);padding:4px 2px;font-size:.72rem;">⚠ NIP belum diisi.</div>';
                return;
              }
              var mine = data.filter(d => String(d.nip) === String(userNip));
              if (!mine.length) {
                el.innerHTML = '<div style="color:var(--muted);padding:4px 2px;font-size:.74rem;">Belum ada absensi hari ini</div>';
                return;
              }
              el.innerHTML = mine.map(d => {
                var c = d.tipe === 'masuk' ? 'var(--green)' : 'var(--amber)';
                return `<div style="display:flex;align-items:center;gap:7px;padding:5px 6px;background:rgba(255,255,255,.03);border-radius:7px;margin-bottom:4px;border:1px solid var(--border);">
              <span style="font-size:.66rem;font-weight:700;color:${c};">${d.tipe.toUpperCase()}</span>
              <span style="font-size:.72rem;color:var(--muted);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${d.nama}</span>
              <span style="font-size:.7rem;color:var(--text);font-variant-numeric:tabular-nums;">${d.waktu.slice(11, 16)}</span>
            </div>`;
              }).join('');
            }).catch(() => { });
        }
        loadSidebarAbsensi();
        setInterval(loadSidebarAbsensi, 20000);
      })();
    
    function openSidebar() {
      document.getElementById('sidebar').classList.add('open');
      document.getElementById('sidebar-overlay').classList.add('show');
      document.body.style.overflow = 'hidden';
    }
    function closeSidebar() {
      document.getElementById('sidebar').classList.remove('open');
      document.getElementById('sidebar-overlay').classList.remove('show');
      document.body.style.overflow = '';
    }
    // Swipe to open
    let _tx = 0;
    document.addEventListener('touchstart', e => { _tx = e.touches[0].clientX; }, { passive: true });
    document.addEventListener('touchend', e => {
      const dx = e.changedTouches[0].clientX - _tx;
      if (_tx < 24 && dx > 60) openSidebar();
      if (dx < -60 && document.getElementById('sidebar').classList.contains('open')) closeSidebar();
    }, { passive: true });

    function createPaginationBar(totalPages) {
      const bar = document.createElement('div');
      bar.className = 'pagination-bar';
      let pageButtons = '';
      for (let i = 1; i <= totalPages; i++) {
        pageButtons += `<button type="button" data-page="${i}">${i}</button>`;
      }
      bar.innerHTML = `
      <div class="pagination-info"></div>
      <div class="pagination-actions">
        <button type="button" data-action="prev">&#8249;</button>
        ${pageButtons}
        <button type="button" data-action="next">&#8250;</button>
      </div>`;
      return bar;
    }

    function updatePaginationBar(bar, page, totalPages) {
      const info = bar.querySelector('.pagination-info');
      if (!info) return;
      info.textContent = `Halaman ${page} dari ${totalPages}`;
      bar.querySelector('[data-action="prev"]').disabled = page === 1;
      bar.querySelector('[data-action="next"]').disabled = page === totalPages;
      bar.querySelectorAll('[data-page]').forEach(btn => {
        const p = parseInt(btn.dataset.page, 10);
        btn.style.background = p === page ? 'var(--accent)' : '';
        btn.style.color = p === page ? '#fff' : '';
        btn.style.borderColor = p === page ? 'var(--accent)' : '';
      });
    }

    function paginateTable(table) {
      if (table.dataset.paginationInitialized) return;
      const tbody = table.tBodies[0];
      if (!tbody) return;
      const rows = Array.from(tbody.rows);
      const pageSize = parseInt(table.dataset.rowsPerPage || '10', 10);
      const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));

      const topBar = createPaginationBar(totalPages);
      const bottomBar = createPaginationBar(totalPages);
      table.parentNode.insertBefore(topBar, table);
      table.parentNode.insertBefore(bottomBar, table.nextSibling);

      function renderPage(page) {
        const start = (page - 1) * pageSize;
        const end = start + pageSize;
        rows.forEach((row, index) => {
          row.style.display = index >= start && index < end ? '' : 'none';
        });
        updatePaginationBar(topBar, page, totalPages);
        updatePaginationBar(bottomBar, page, totalPages);
        table.dataset.currentPage = page;
      }

      function handleClick(event) {
        const button = event.target.closest('button');
        if (!button) return;
        const currentPage = parseInt(table.dataset.currentPage || '1', 10);
        let nextPage = currentPage;
        if (button.dataset.action === 'prev') nextPage = Math.max(1, currentPage - 1);
        else if (button.dataset.action === 'next') nextPage = Math.min(totalPages, currentPage + 1);
        else if (button.dataset.page) nextPage = parseInt(button.dataset.page, 10);
        renderPage(nextPage);
      }

      topBar.addEventListener('click', handleClick);
      bottomBar.addEventListener('click', handleClick);
      table.dataset.paginationInitialized = 'true';
      renderPage(1);
    }

    document.addEventListener('DOMContentLoaded', function () {
      document.querySelectorAll('.data-table:not([data-server-paginated])').forEach(paginateTable);

      // ── Rupiah input formatter ──────────────────────────────────────────
      function formatRupiah(val) {
        // Buang desimal (.00) dulu sebelum format
        var n = Math.round(parseFloat(String(val).replace(/,/g, '.')) || 0);
        if (!n) return '';
        return n.toLocaleString('id-ID');
      }
      window.formatRupiah = formatRupiah;

      document.querySelectorAll('.rupiah-input').forEach(function(el) {
        var raw = el.nextElementSibling;
        el.addEventListener('input', function() {
          var digits = el.value.replace(/\D/g, '');
          el.value = digits ? parseInt(digits, 10).toLocaleString('id-ID') : '';
          if (raw) raw.value = digits;
        });
        el.closest('form').addEventListener('submit', function() {
          var digits = el.value.replace(/\D/g, '');
          if (raw) raw.value = digits;
        });
      });
    });

    (function () {
      var btn = document.getElementById('btn-notif');
      if (!btn) return;
      var badge = document.getElementById('notif-badge');
      var dropdown = document.getElementById('notif-dropdown');
      var list = document.getElementById('notif-list');
      var readAll = document.getElementById('notif-read-all');
      var enableBtn = document.getElementById('notif-enable');
      var seenIds = null;

      // ponytail: notifikasi browser hanya saat tab terbuka (polling 30 dtk);
      // butuh Web Push + VAPID kalau harus masuk saat tab ditutup.
      function updateEnableBtn() {
        if (!enableBtn) return;
        if (!('Notification' in window)) { enableBtn.style.display = 'none'; return; }
        if (Notification.permission === 'granted') {
          enableBtn.textContent = 'Notifikasi browser aktif';
          enableBtn.disabled = true;
          enableBtn.style.opacity = '.6';
        } else if (Notification.permission === 'denied') {
          enableBtn.textContent = 'Notifikasi browser diblokir';
          enableBtn.disabled = true;
          enableBtn.style.opacity = '.6';
        }
      }
      if (enableBtn) {
        updateEnableBtn();
        enableBtn.addEventListener('click', function () {
          Notification.requestPermission().then(updateEnableBtn);
        });
      }

      function notifyNew(items) {
        if (!('Notification' in window) || Notification.permission !== 'granted') return;
        if (seenIds === null) {
          seenIds = {};
          items.forEach(function (n) { seenIds[n.id] = true; });
          return;
        }
        items.forEach(function (n) {
          if (seenIds[n.id]) return;
          seenIds[n.id] = true;
          if (n.dibaca) return;
          try {
            var notif = new Notification(n.judul || 'Notifikasi', {
              body: n.pesan || '',
              icon: '/static/icons/icon-192.png',
              tag: 'notif-' + n.id
            });
            notif.onclick = function () {
              window.focus();
              if (n.link) window.location.href = n.link;
              notif.close();
            };
          } catch (e) { }
        });
      }

      function postRead(id) {
        return fetch('/api/notifikasi/baca', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(id ? { id: id } : {})
        });
      }

      function render(data) {
        var unread = data.unread || 0;
        if (unread > 0) {
          badge.style.display = 'inline-block';
          badge.textContent = unread > 99 ? '99+' : String(unread);
        } else {
          badge.style.display = 'none';
        }
        list.innerHTML = '';
        var items = data.items || [];
        if (!items.length) {
          var empty = document.createElement('div');
          empty.style.cssText = 'padding:14px;text-align:center;color:var(--muted);font-size:.76rem;';
          empty.textContent = 'Belum ada notifikasi';
          list.appendChild(empty);
          return;
        }
        items.forEach(function (n) {
          var item = document.createElement('a');
          item.href = '#';
          item.style.cssText = 'display:block;padding:8px 10px;border-radius:8px;text-decoration:none;color:var(--text);border:1px solid ' + (n.dibaca ? 'transparent' : 'var(--border)') + ';background:' + (n.dibaca ? 'transparent' : 'var(--surface2)') + ';margin-bottom:6px;';
          var title = document.createElement('div');
          title.style.cssText = 'font-size:.78rem;font-weight:700;display:flex;justify-content:space-between;gap:8px;';
          var judul = document.createElement('span');
          judul.textContent = n.judul || '';
          var time = document.createElement('span');
          time.style.cssText = 'font-weight:400;color:var(--muted);font-size:.68rem;white-space:nowrap;';
          time.textContent = n.dibuat || '';
          title.appendChild(judul);
          title.appendChild(time);
          item.appendChild(title);
          if (n.pesan) {
            var msg = document.createElement('div');
            msg.style.cssText = 'font-size:.74rem;color:var(--muted);margin-top:2px;';
            msg.textContent = n.pesan;
            item.appendChild(msg);
          }
          item.addEventListener('click', function (ev) {
            ev.preventDefault();
            var go = function () { window.location.href = n.link || '/'; };
            if (n.dibaca) { go(); return; }
            postRead(n.id).then(go).catch(go);
          });
          list.appendChild(item);
        });
      }

      function load() {
        fetch('/api/notifikasi')
          .then(function (r) { return r.json(); })
          .then(function (data) { render(data); notifyNew(data.items || []); })
          .catch(function () { });
      }

      btn.addEventListener('click', function (ev) {
        ev.stopPropagation();
        var isOpen = dropdown.style.display !== 'none';
        dropdown.style.display = isOpen ? 'none' : 'block';
        if (!isOpen) load();
      });
      dropdown.addEventListener('click', function (ev) { ev.stopPropagation(); });
      document.addEventListener('click', function () { dropdown.style.display = 'none'; });

      if (readAll) {
        readAll.addEventListener('click', function () {
          postRead().then(load).catch(function () { });
        });
      }

      load();
      setInterval(load, 30000);
    })();

    if ('serviceWorker' in navigator) {
      window.addEventListener('load', function () {
        navigator.serviceWorker.register('/sw.js').catch(function () { });
      });
    }
  
