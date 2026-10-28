// Scalability measurement: how does commitWindowUpdate's gas cost grow with
// the number of trades in the window? _windowScore loops once over
// tradeIds, so gas should scale linearly in window size; this measures that
// directly rather than just asserting it from reading the Solidity loop.
const { ethers } = require("hardhat");
const fs = require("fs");
const path = require("path");

const WINDOW_SIZES = [1, 5, 10, 20, 50, 100];

async function main() {
  const signers = await ethers.getSigners();
  const buyer = signers[0];
  // A fresh, never-before-used seller per trial isolates the window-size
  // effect: every seller's FIRST commitWindowUpdate call pays the same
  // one-time cold-storage SSTORE surcharge (see measureGas.js's documented
  // outlier), so reusing one seller across growing window sizes would have
  // confounded "warm vs. cold write" with "more trades in the loop" -- an
  // earlier version of this script did exactly that and produced a
  // non-monotonic (and wrong) result for this reason.
  if (signers.length < WINDOW_SIZES.length + 1) {
    throw new Error(`need ${WINDOW_SIZES.length + 1} signers, Hardhat default network only provides ${signers.length}`);
  }

  const TradeReliability = await ethers.getContractFactory("TradeReliability");
  const contract = await TradeReliability.deploy();
  await contract.waitForDeployment();

  const results = [];
  let nextTradeId = 0;

  for (let idx = 0; idx < WINDOW_SIZES.length; idx++) {
    const windowSize = WINDOW_SIZES[idx];
    const seller = signers[idx + 1]; // fresh seller per trial
    const ids = [];
    for (let i = 0; i < windowSize; i++) {
      await (await contract.connect(seller).commitTrade(buyer.address, 0, i % 24, 1_000_000)).wait();
      await (await contract.connect(seller).confirmDelivery(nextTradeId, 950_000, true)).wait();
      ids.push(nextTradeId);
      nextTradeId++;
    }

    const tx = await (
      await contract.connect(seller).commitWindowUpdate(seller.address, ids, 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
    ).wait();
    results.push({ windowSize, gasUsed: Number(tx.gasUsed) });
    console.log(`  window size ${String(windowSize).padStart(3)}: gas = ${tx.gasUsed}`);
  }

  // simple linear regression gas ~ a + b*windowSize, to report marginal
  // per-trade cost and fixed overhead separately.
  const n = results.length;
  const sumX = results.reduce((s, r) => s + r.windowSize, 0);
  const sumY = results.reduce((s, r) => s + r.gasUsed, 0);
  const sumXY = results.reduce((s, r) => s + r.windowSize * r.gasUsed, 0);
  const sumX2 = results.reduce((s, r) => s + r.windowSize * r.windowSize, 0);
  const b = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  const a = (sumY - b * sumX) / n;

  console.log(`\nLinear fit: gas ~= ${a.toFixed(0)} + ${b.toFixed(1)} * windowSize`);
  console.log(`(fixed overhead ~${a.toFixed(0)} gas, marginal cost ~${b.toFixed(1)} gas per additional trade in the window)`);

  const outPath = path.join(__dirname, "..", "..", "results", "blockchain_gas_scaling.json");
  fs.writeFileSync(outPath, JSON.stringify({ results, fit: { intercept: a, slope: b } }, null, 2));
  console.log("\nsaved:", outPath);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
