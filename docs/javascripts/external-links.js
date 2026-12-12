document$.subscribe(() => {
  for (const link of document.querySelectorAll("a[href]")) {
    if (link.hostname && link.hostname !== location.hostname) {
      link.target = "_blank";
      link.rel = "noopener";
    }
  }
});
