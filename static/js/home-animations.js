/**
 * FastDSO home page entrance animations.
 * Uses GSAP core patterns: timeline sequencing, stagger, matchMedia, quickTo.
 */
(function initHomeAnimations() {
  if (typeof gsap === "undefined") return;

  const root = document.querySelector("[data-home-animations]");
  if (!root) return;

  const banner = root.querySelector(".js-home-banner");
  const cards = root.querySelectorAll(".js-home-card");
  if (!banner && !cards.length) return;

  const mm = gsap.matchMedia();

  mm.add(
    {
      reduceMotion: "(prefers-reduced-motion: reduce)",
    },
    (context) => {
      const { reduceMotion } = context.conditions;
      const targets = [banner, ...cards].filter(Boolean);

      if (reduceMotion) {
        gsap.set(targets, { autoAlpha: 1, y: 0, scale: 1 });
        return;
      }

      const tl = gsap.timeline({ defaults: { ease: "power2.out" } });

      if (banner) {
        tl.from(banner, { y: 28, autoAlpha: 0, duration: 0.65 });
      }

      if (cards.length) {
        tl.from(
          cards,
          {
            y: 36,
            autoAlpha: 0,
            scale: 0.96,
            duration: 0.5,
            stagger: { amount: 0.45, from: "start" },
          },
          banner ? "-=0.25" : 0
        );
      }

      const hoverController = new AbortController();
      const { signal } = hoverController;

      cards.forEach((card) => {
        const lift = gsap.quickTo(card, "y", { duration: 0.3, ease: "power2.out" });
        const scale = gsap.quickTo(card, "scale", { duration: 0.3, ease: "power2.out" });

        card.addEventListener(
          "mouseenter",
          () => {
            lift(-6);
            scale(1.02);
          },
          { signal }
        );
        card.addEventListener(
          "mouseleave",
          () => {
            lift(0);
            scale(1);
          },
          { signal }
        );
      });

      return () => hoverController.abort();
    },
    root
  );
})();
