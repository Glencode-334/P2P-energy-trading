// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title TradeReliability
/// @notice On-chain port of src/trade_reliability.py + the commit/deliver/
/// cancel/dispute lifecycle from src/trade_simulator.py. Every quantity is
/// a fixed-point integer scaled by SCALE (1e6 == 1.0) since Solidity has no
/// floating point; this is a pure-ratio computation (no exp/log needed) so
/// the port is exact, not an approximation.
contract TradeReliability {
    uint256 public constant SCALE = 1e6;
    // Floored denominator for the accuracy ratio, matching
    // delivery_accuracy_ratio(..., floor_kWh=0.05) in trade_reliability.py.
    uint256 public constant FLOOR_KWH = 50_000; // 0.05 kWh, scaled by 1e6

    enum Status { Open, Delivered, Cancelled }

    struct Trade {
        address seller;
        address buyer;
        uint32 day;
        uint32 hour;
        uint256 promisedKWh;   // scaled by SCALE
        uint256 deliveredKWh;  // scaled by SCALE
        Status status;
        bool onTime;
        bool disputed;
    }

    Trade[] public trades;
    mapping(address => uint256[]) public tradesBySeller;
    mapping(address => uint256) public reputation;      // scaled by SCALE
    mapping(address => bool) public initialized;

    // commitWindowUpdate recomputes and overwrites a seller's stored
    // reputation. The underlying trade data it reads is already
    // tamper-resistant (set only by the seller/buyer of each specific
    // trade), but *triggering* that recomputation for someone else's
    // address, at a time of the caller's own choosing, is a separate
    // capability that must not be open to anyone. Restricted to the seller
    // themselves (self-triggering their own update) or a registered oracle
    // (so an automated process can force periodic updates and prevent a
    // seller from only ever updating after good trades -- see paper
    // Section VII / self-review notes for the residual gaming-vector
    // discussion this mitigates but does not fully eliminate).
    address public oracle;

    event OracleTransferred(address indexed previousOracle, address indexed newOracle);

    constructor() {
        oracle = msg.sender;
        emit OracleTransferred(address(0), msg.sender);
    }

    function setOracle(address newOracle) external {
        require(msg.sender == oracle, "only the registered oracle may transfer the role");
        require(newOracle != address(0), "oracle cannot be the zero address");
        emit OracleTransferred(oracle, newOracle);
        oracle = newOracle;
    }

    event TradeCommitted(uint256 indexed tradeId, address indexed seller, address indexed buyer,
                          uint32 day, uint32 hour, uint256 promisedKWh);
    event TradeDelivered(uint256 indexed tradeId, uint256 deliveredKWh, bool onTime);
    event TradeCancelled(uint256 indexed tradeId);
    event TradeDisputed(uint256 indexed tradeId);
    event ReputationUpdated(address indexed seller, uint256 score, uint256 newReputation);

    function commitTrade(address buyer, uint32 day, uint32 hour, uint256 promisedKWh)
        external returns (uint256 tradeId)
    {
        tradeId = trades.length;
        trades.push(Trade({
            seller: msg.sender, buyer: buyer, day: day, hour: hour,
            promisedKWh: promisedKWh, deliveredKWh: 0,
            status: Status.Open, onTime: false, disputed: false
        }));
        tradesBySeller[msg.sender].push(tradeId);
        emit TradeCommitted(tradeId, msg.sender, buyer, day, hour, promisedKWh);
    }

    function confirmDelivery(uint256 tradeId, uint256 deliveredKWh, bool onTime) external {
        Trade storage t = trades[tradeId];
        require(t.seller == msg.sender, "only seller reports delivery");
        require(t.status == Status.Open, "trade not open");
        t.deliveredKWh = deliveredKWh;
        t.onTime = onTime;
        t.status = Status.Delivered;
        emit TradeDelivered(tradeId, deliveredKWh, onTime);
    }

    function cancelTrade(uint256 tradeId) external {
        Trade storage t = trades[tradeId];
        require(t.seller == msg.sender, "only seller can cancel");
        require(t.status == Status.Open, "trade not open");
        t.status = Status.Cancelled;
        emit TradeCancelled(tradeId);
    }

    function raiseDispute(uint256 tradeId) external {
        Trade storage t = trades[tradeId];
        require(t.buyer == msg.sender, "only buyer can dispute");
        t.disputed = true;
        emit TradeDisputed(tradeId);
    }

    /// @notice Free (view) query: aggregate a window of trades into the four
    /// bounded indicators + weighted score, without touching storage.
    /// Mirrors window_reliability_score() in trade_reliability.py exactly,
    /// including the ratio-of-sums accuracy computation (not a mean of
    /// per-trade ratios -- see that file's docstring for why).
    function windowScore(
        uint256[] calldata tradeIds,
        uint256 wAccuracy, uint256 wTimeliness, uint256 wCancellation, uint256 wDispute
    ) external view returns (
        uint256 accuracy, uint256 timeliness, uint256 cancellationRate, uint256 disputeRate, uint256 score
    ) {
        return _windowScore(tradeIds, wAccuracy, wTimeliness, wCancellation, wDispute);
    }

    /// @notice State-changing version: computes the window score and applies
    /// the Eq. 2-style moving average against the seller's stored
    /// reputation (initialized to 0.5 on first use, per the base paper's
    /// Section IV-A). This is the transaction whose gas cost represents
    /// "on-chain reputation calculation" for the latency/cost comparison.
    function commitWindowUpdate(
        address seller, uint256[] calldata tradeIds,
        uint256 wAccuracy, uint256 wTimeliness, uint256 wCancellation, uint256 wDispute,
        uint256 alpha, uint256 beta
    ) external returns (uint256 newReputation) {
        require(msg.sender == seller || msg.sender == oracle, "only the seller or the registered oracle may trigger this update");
        require(alpha + beta == SCALE, "alpha+beta must equal 1.0");
        (, , , , uint256 score) = _windowScore(tradeIds, wAccuracy, wTimeliness, wCancellation, wDispute);

        uint256 prev = initialized[seller] ? reputation[seller] : SCALE / 2;
        newReputation = (alpha * score + beta * prev) / SCALE;
        reputation[seller] = newReputation;
        initialized[seller] = true;
        emit ReputationUpdated(seller, score, newReputation);
    }

    function _windowScore(
        uint256[] calldata tradeIds,
        uint256 wAccuracy, uint256 wTimeliness, uint256 wCancellation, uint256 wDispute
    ) internal view returns (
        uint256 accuracy, uint256 timeliness, uint256 cancellationRate, uint256 disputeRate, uint256 score
    ) {
        require(tradeIds.length > 0, "empty window");
        uint256 totalPromised;
        uint256 totalDelivered;
        uint256 onTimeCount;
        uint256 cancelledCount;
        uint256 disputedCount;

        for (uint256 i = 0; i < tradeIds.length; i++) {
            Trade storage t = trades[tradeIds[i]];
            totalPromised += t.promisedKWh;
            totalDelivered += t.deliveredKWh; // 0 for cancelled trades by construction
            if (t.status == Status.Cancelled) cancelledCount++;
            if (t.status == Status.Delivered && t.onTime) onTimeCount++;
            if (t.disputed) disputedCount++;
        }

        uint256 n = tradeIds.length;
        accuracy = _accuracyRatio(totalPromised, totalDelivered);
        timeliness = (onTimeCount * SCALE) / n;
        cancellationRate = (cancelledCount * SCALE) / n;
        disputeRate = (disputedCount * SCALE) / n;

        uint256 wSum = wAccuracy + wTimeliness + wCancellation + wDispute;
        require(wSum > 0, "weights sum to zero");

        score = (
            wAccuracy * accuracy
            + wTimeliness * timeliness
            + wCancellation * (SCALE - cancellationRate)
            + wDispute * (SCALE - disputeRate)
        ) / wSum;
    }

    function _accuracyRatio(uint256 promised, uint256 delivered) internal pure returns (uint256) {
        if (promised == 0 && delivered == 0) return SCALE;
        uint256 denom = promised > FLOOR_KWH ? promised : FLOOR_KWH;
        uint256 diff = delivered > promised ? delivered - promised : promised - delivered;
        if (diff >= denom) return 0;
        return SCALE - (diff * SCALE) / denom;
    }

    function tradeCount() external view returns (uint256) {
        return trades.length;
    }

    function sellerTradeIds(address seller) external view returns (uint256[] memory) {
        return tradesBySeller[seller];
    }
}
