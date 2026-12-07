# Browser bundles

- Cytoscape.js 3.33.1 comes from the `cytoscape@3.33.1` npm tarball at `package/dist/cytoscape.min.js`. [Upstream package](https://www.npmjs.com/package/cytoscape/v/3.33.1)
- Plotly.js Cartesian 3.1.0 comes from the `plotly.js-cartesian-dist-min@3.1.0` npm tarball at `package/plotly-cartesian.min.js`. [Upstream package](https://www.npmjs.com/package/plotly.js-cartesian-dist-min/v/3.1.0)

The files are embedded in each export. Both bundles carry license notices. The MIT licenses from the tarballs are included alongside the bundles.

Reports with a surface use Plotly.js Strict 3.1.0, which provides the Cartesian traces and `surface` in one bundle and works under the report's content security policy. The file comes from `package/plotly-strict.min.js` in the `plotly.js-strict-dist-min@3.1.0` npm tarball. It uses the same Plotly license. [Upstream package](https://www.npmjs.com/package/plotly.js-strict-dist-min/v/3.1.0)
