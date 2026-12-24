import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://gr-book-recommender.netlify.app",
  integrations: [
    starlight({
      title: "gr-book-recommender",
      description:
        "How to build a two-stage book recommender, and why each step is done that way.",
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: "https://github.com/ctoruno/gr-book-recommender",
        },
      ],
      components: {
        Footer: "./src/components/Footer.astro",
        PageTitle: "./src/components/PageTitle.astro",
      },
      sidebar: [
        {
          label: "How we build it",
          items: ["overview", "data", "retrieval", "ranking", "app", "deployment"].map(
            (page) => `docs/${page}`,
          ),
        },
        { label: "Look it up", items: ["docs/glossary", "docs/references"] },
      ],
    }),
  ],
});
