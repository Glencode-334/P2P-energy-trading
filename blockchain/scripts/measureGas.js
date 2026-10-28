// Runs 100 instances of each reputation-calculation transaction on the
// local Hardhat network and reports average/min/max gas cost, matching the
// base paper's own Table 3 methodology ("average latency and execution
// cost of 100 transaction instances"). Local-network latency is near-zero
// and NOT a stand-in for real Sepolia block-time latency (~15s per the
// paper) -- gas cost is network-independent and deterministic, so that
// part of the comparison is meaningful here; latency is not, and would
// need an actual testnet deployment to measure honestly.
const { ethers } = require("hardhat");
const fs = require("fs");
const path = require("path");

const N = 100;

function stats(arr) {
  const nums = arr.map((x) => Number(x));
  const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
  const min = Math.min(...nums);
  const max = Math.max(...nums);
  const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;
  return { mean, min, max, std: Math.sqrt(variance), n: nums.length };
}

async function main() {
  const [, seller, buyer] = await ethers.getSigners();

  const TradeReliability = await ethers.getContractFactory("TradeReliability");
  const trade = await TradeReliability.deploy();
  await trade.waitForDeployment();

  const GridReputation = await ethers.getContractFactory("GridReputation");
  const grid = await GridReputation.deploy();
  await grid.waitForDeployment();

  const results = {};

  // --- TradeReliability: commitTrade ---
  let gasCommit = [];
  for (let i = 0; i < N; i++) {
    const tx = await (await trade.connect(seller).commitTrade(buyer.address, 0, i % 24, 1_000_000)).wait();
    gasCommit.push(tx.gasUsed);
  }
  results.commitTrade = stats(gasCommit);

  // --- TradeReliability: confirmDelivery ---
  let gasDeliver = [];
  for (let i = 0; i < N; i++) {
    const tx = await (await trade.connect(seller).confirmDelivery(i, 950_000, true)).wait();
    gasDeliver.push(tx.gasUsed);
  }
  results.confirmDelivery = stats(gasDeliver);

  // --- TradeReliability: commitWindowUpdate (the "reputation calculation" transaction) ---
  let gasUpdate = [];
  for (let i = 0; i < N; i++) {
    const tx = await (
      await trade.connect(seller).commitWindowUpdate(seller.address, [i], 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
    ).wait();
    gasUpdate.push(tx.gasUsed);
  }
  results.commitWindowUpdate = stats(gasUpdate);

  // --- GridReputation: submitScore (the "reputation calculation" transaction) ---
  let gasSubmit = [];
  for (let i = 0; i < N; i++) {
    const ind1 = 200_000 + (i * 6173) % 800_000; // varying but valid [0, SCALE] inputs
    const ind2 = 100_000 + (i * 9371) % 900_000;
    const tx = await (
      await grid.submitScore(buyer.address, ind1, ind2, 500_000, 500_000, 500_000, 500_000)
    ).wait();
    gasSubmit.push(tx.gasUsed);
  }
  results.submitScore = stats(gasSubmit);

  console.log(`\nGas cost over ${N} transaction instances (local Hardhat network, deterministic):\n`);
  for (const [name, s] of Object.entries(results)) {
    console.log(`  ${name.padEnd(20)} mean=${s.mean.toFixed(0).padStart(7)}  min=${s.min.toString().padStart(7)}  max=${s.max.toString().padStart(7)}  std=${s.std.toFixed(1)}`);
  }

  const outPath = path.join(__dirname, "..", "..", "results", "blockchain_gas_costs.json");
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(results, (k, v) => (typeof v === "bigint" ? v.toString() : v), 2));
  console.log("\nsaved:", outPath);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
