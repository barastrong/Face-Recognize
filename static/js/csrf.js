(function () {
  var meta = document.querySelector('meta[name="csrf-token"]');
  var token = meta ? meta.content : '';
  if (!token) return;

  function inject(form) {
    if (!/^(post|put|patch|delete)$/i.test(form.method || 'get')) return;
    if (form.querySelector('input[name="_csrf"]')) return;
    var input = document.createElement('input');
    input.type = 'hidden';
    input.name = '_csrf';
    input.value = token;
    form.appendChild(input);
  }

  document.addEventListener('submit', function (e) {
    if (e.target && e.target.tagName === 'FORM') inject(e.target);
  }, true);

  var origFetch = window.fetch;
  window.fetch = function (input, init) {
    var url = typeof input === 'string' ? input : (input && input.url) || '';
    var method = (init && init.method) || (input && input.method) || 'GET';
    var sameOrigin = !/^https?:\/\//i.test(url) || url.indexOf(location.origin) === 0;
    if (sameOrigin && !/^(get|head|options)$/i.test(method)) {
      init = init || {};
      var headers = new Headers(init.headers || (input && input.headers) || {});
      if (!headers.has('X-CSRF-Token')) headers.set('X-CSRF-Token', token);
      init.headers = headers;
    }
    return origFetch.call(this, input, init);
  };
})();
