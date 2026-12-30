/* The two networks of the breaking demo (cut.js) at work beside the page, so that it can be scrolled and the block turned
 * while a hit is worked out.  The page sends the settings and weights of both once ("start") and then one call at a time:
 * { id, which: "cracks" or "fracture", what: the arguments of predict }.  The answer has the same id. */
"use strict";
self.window = self;                                             // fracture.js and cracks.js add their classes to it
importScripts("fracture.js?v=20261230a", "cracks.js?v=20261230a");
const nets = {};
onmessage = ({ data: { id, which, what } }) => {
  try {
    let out = null;
    if (which === "start") {
      const [cracks, fracture] = what;
      nets.cracks = new CrackModel(...cracks);
      if (fracture) nets.fracture = new FractureModel(...fracture);
    } else out = nets[which].predict(...what);
    postMessage({ id, out });
  } catch (e) { postMessage({ id, error: e && e.message ? e.message : String(e) }); }
};
