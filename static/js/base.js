      (function () {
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
      document.querySelectorAll('.data-table').forEach(paginateTable);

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
  
