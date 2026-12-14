function openEdit(id, nama, nip, divisiId) {
  document.getElementById('edit-nama').value = nama;
  document.getElementById('edit-nip').value = nip;
  document.getElementById('edit-divisi').value = divisiId || '';
  document.getElementById('edit-form').action = '/admin/karyawan/edit/' + id;
  // Load foto
  fetch('/api/karyawan/' + id + '/photos')
    .then(r => r.json())
    .then(urls => {
      const list = document.getElementById('edit-foto-list');
      const wrap = document.getElementById('edit-foto-preview');
      if (urls.length) {
        list.innerHTML = urls.map(u =>
          `<img src="${u}" style="width:56px;height:56px;border-radius:8px;object-fit:cover;border:1px solid var(--border);" onerror="this.style.display='none'">`
        ).join('');
        wrap.style.display = '';
      } else {
        wrap.style.display = 'none';
      }
    }).catch(() => { document.getElementById('edit-foto-preview').style.display='none'; });
  new bootstrap.Modal(document.getElementById('modalEdit')).show();
}
