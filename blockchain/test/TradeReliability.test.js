const { expect } = require("chai");
const { ethers } = require("hardhat");
const fixtures = require("./fixtures/cross_validation.json");

const SCALE = 1_000_000;
const TOLERANCE = 2; // allow +-2 units (of 1e6) rounding slack between Python and Solidity integer division

function closeTo(actual, expected, label) {
  const diff = Math.abs(Number(actual) - Number(expected));
  expect(diff, `${label}: expected ${expected}, got ${actual}`).to.be.at.most(TOLERANCE);
}

describe("TradeReliability", function () {
  let contract, seller, buyer;

  beforeEach(async function () {
    [, seller, buyer] = await ethers.getSigners();
    const Factory = await ethers.getContractFactory("TradeReliability");
    contract = await Factory.deploy();
    await contract.waitForDeployment();
  });

  it("commits, delivers, cancels and disputes trades, and reports counts correctly", async function () {
    await contract.connect(seller).commitTrade(buyer.address, 0, 8, 2_000_000);
    await contract.connect(seller).commitTrade(buyer.address, 0, 9, 1_000_000);

    await contract.connect(seller).confirmDelivery(0, 1_950_000, true);
    await contract.connect(seller).cancelTrade(1);
    await contract.connect(buyer).raiseDispute(0);

    const ids = await contract.sellerTradeIds(seller.address);
    expect(ids.length).to.equal(2);

    const t0 = await contract.trades(0);
    expect(t0.deliveredKWh).to.equal(1_950_000n);
    expect(t0.disputed).to.equal(true);

    const t1 = await contract.trades(1);
    expect(t1.status).to.equal(2); // Cancelled
  });

  it("rejects commitWindowUpdate from a third party who is neither the seller nor the oracle (access-control fix)", async function () {
    const [deployer, , , attacker] = await ethers.getSigners(); // deployer == oracle by default

    await contract.connect(seller).commitTrade(buyer.address, 0, 8, 2_000_000);
    await contract.connect(seller).confirmDelivery(0, 1_950_000, true);

    await expect(
      contract.connect(attacker).commitWindowUpdate(seller.address, [0], 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
    ).to.be.revertedWith("only the seller or the registered oracle may trigger this update");

    // the seller themselves may still trigger their own update ...
    await expect(
      contract.connect(seller).commitWindowUpdate(seller.address, [0], 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
    ).to.not.be.reverted;

    // ... and so may the registered oracle, on the seller's behalf.
    await expect(
      contract.connect(deployer).commitWindowUpdate(seller.address, [0], 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
    ).to.not.be.reverted;
  });

  it("rejects confirmDelivery from a non-seller and double-settlement", async function () {
    await contract.connect(seller).commitTrade(buyer.address, 0, 8, 2_000_000);
    await expect(contract.connect(buyer).confirmDelivery(0, 1_000_000, true)).to.be.revertedWith(
      "only seller reports delivery"
    );
    await contract.connect(seller).confirmDelivery(0, 1_900_000, true);
    await expect(contract.connect(seller).cancelTrade(0)).to.be.revertedWith("trade not open");
  });

  describe("cross-validation against the Python reference implementation", function () {
    for (const scenario of fixtures.trade_scenarios) {
      it(`matches Python output for scenario ${scenario.label}`, async function () {
        const [, s] = await ethers.getSigners();
        const ids = [];
        for (const e of scenario.events) {
          const tx = await contract.connect(s).commitTrade(buyer.address, 0, ids.length, e.promisedKWh);
          const receipt = await tx.wait();
          const tradeId = ids.length; // sequential, since this contract instance is fresh per test
          ids.push(tradeId);

          if (e.cancelled) {
            await contract.connect(s).cancelTrade(tradeId);
          } else {
            await contract.connect(s).confirmDelivery(tradeId, e.deliveredKWh, e.onTime);
          }
          if (e.disputed) {
            await contract.connect(buyer).raiseDispute(tradeId);
          }
        }

        const [accuracy, timeliness, cancellationRate, disputeRate, score] = await contract.windowScore(
          ids,
          scenario.weights.wAccuracy,
          scenario.weights.wTimeliness,
          scenario.weights.wCancellation,
          scenario.weights.wDispute
        );

        closeTo(accuracy, scenario.expected.accuracy, "accuracy");
        closeTo(timeliness, scenario.expected.timeliness, "timeliness");
        closeTo(cancellationRate, scenario.expected.cancellationRate, "cancellationRate");
        closeTo(disputeRate, scenario.expected.disputeRate, "disputeRate");
        closeTo(score, scenario.expected.score, "score");
      });
    }
  });

  describe("gas cost measurement", function () {
    it("reports gas used for each transaction type", async function () {
      const [, s, b] = await ethers.getSigners();

      const commitTx = await (await contract.connect(s).commitTrade(b.address, 0, 8, 2_000_000)).wait();
      const deliverTx = await (await contract.connect(s).confirmDelivery(0, 1_900_000, true)).wait();

      await (await contract.connect(s).commitTrade(b.address, 0, 9, 1_000_000)).wait();
      const cancelTx = await (await contract.connect(s).cancelTrade(1)).wait();

      const disputeTx = await (await contract.connect(b).raiseDispute(0)).wait();

      const updateTx = await (
        await contract.connect(s).commitWindowUpdate(s.address, [0, 1], 250_000, 250_000, 250_000, 250_000, 500_000, 500_000)
      ).wait();

      console.log("    gas: commitTrade        =", commitTx.gasUsed.toString());
      console.log("    gas: confirmDelivery     =", deliverTx.gasUsed.toString());
      console.log("    gas: cancelTrade         =", cancelTx.gasUsed.toString());
      console.log("    gas: raiseDispute        =", disputeTx.gasUsed.toString());
      console.log("    gas: commitWindowUpdate  =", updateTx.gasUsed.toString());

      expect(commitTx.gasUsed).to.be.gt(0);
    });
  });
});
