function openEditUser(id, email, username, role, nip) {
  document.getElementById('eu-email').value = email;
  document.getElementById('eu-username').value = username;
  document.getElementById('eu-role').value = role;
  document.getElementById('eu-nip').value = nip;
  document.getElementById('edit-user-form').action = '/admin/users/edit/' + id;
  new bootstrap.Modal(document.getElementById('modalEditUser')).show();
}
