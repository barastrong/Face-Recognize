  const today = window.TODAY || '';

  let _buktiDataUrl = null;
  let _buktiFileName = null;

  function resetForm() {
    document.getElementById('form-izin').reset();
    _buktiDataUrl = null; _buktiFileName = null;
    document.getElementById('bukti-preview').style.display = 'none';
    document.getElementById('form-msg').innerHTML = '';
    document.getElementById('btn-ajukan').disabled = false;
    document.getElementById('btn-ajukan').innerHTML = '<i class="bi bi-send"></i> Ajukan';
  }

  function previewBukti(input) {
    const preview = document.getElementById('bukti-preview');
    const img     = document.getElementById('bukti-img');
    const name    = document.getElementById('bukti-name');
    if (!input.files || !input.files[0]) {
      preview.style.display = 'none';
      return;
    }
    const f = input.files[0];
    if (f.size > 5 * 1024 * 1024) {
      alert('Ukuran file maksimal 5 MB.');
      input.value = '';
      preview.style.display = 'none';
      return;
    }
    _buktiFileName = f.name;
    const reader = new FileReader();
    reader.onload = e => {
      _buktiDataUrl = e.target.result;
      img.src = _buktiDataUrl;
      name.textContent = f.name;
      preview.style.display = 'block';
    };
    reader.readAsDataURL(f);
  }

  function clearBukti() {
    document.getElementById('izin-bukti').value = '';
    _buktiDataUrl = null; _buktiFileName = null;
    document.getElementById('bukti-preview').style.display = 'none';
  }

  document.getElementById('form-izin').addEventListener('submit', function(e) {
    e.preventDefault();
    const btn = document.getElementById('btn-ajukan');
    const msg = document.getElementById('form-msg');
    if (!_buktiFileName) {
      msg.innerHTML = `<div class="alert alert-danger py-2 mb-0" style="border-radius:10px;">
        <i class="bi bi-x-circle-fill"></i> Bukti wajib diunggah (surat / foto / dokumen).
      </div>`;
      return;
    }
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" style="width:14px;height:14px;border-width:2px;display:inline-block;border-style:solid;border-top-color:transparent;border-right-color:transparent;border-bottom-color:var(--accent);border-left-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite;"></span> Mengirim…';

    const form = this;
    const formData = new FormData(form);
    fetch(form.action, { method: form.method, body: formData })
      .then(r => r.redirected ? window.location.href = r.url : r.json())
      .then(data => {
        if (data && data.msg) {
          msg.innerHTML = `<div class="alert alert-${data.success ? 'success' : 'danger'} py-2 mb-0" style="border-radius:10px;">
            ${data.success ? '<i class="bi bi-check-circle-fill"></i>' : '<i class="bi bi-x-circle-fill"></i>'}
            ${data.msg}
          </div>`;
          if (data.success) {
            setTimeout(() => { window.location.href = window.location.href; }, 1200);
          }
        }
      })
      .catch(() => {
        msg.innerHTML = `<div class="alert alert-danger py-2 mb-0" style="border-radius:10px;">
          <i class="bi bi-x-circle-fill"></i> Gagal terhubung ke server. Coba lagi.
        </div>`;
        btn.disabled = false;
        btn.innerHTML = '<i class="bi bi-send"></i> Ajukan';
      });
  });

  function openEdit(id, tanggal, jenis, keterangan) {
    document.getElementById('edit-tanggal').value = tanggal;
    document.getElementById('edit-jenis').value = jenis;
    document.getElementById('edit-ket').value = keterangan || '';
    document.getElementById('form-edit').action = '/surat-izin/edit/' + id;
    const modal = new bootstrap.Modal(document.getElementById('modal-edit-izin'));
    modal.show();
  }
