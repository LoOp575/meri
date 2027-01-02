from Backend.swmp_data_center import build_coin_data


def test_coin_data_center_preserves_missing_supply_and_market_provenance():
    result = build_coin_data(
        symbol="ABCUSDT",
        contract={"symbol": "ABCUSDT", "baseAsset": "ABC", "quoteAsset": "USDT",
                  "contractType": "PERPETUAL", "status": "TRADING", "onboardDate": 123},
        spot_ticker={"lastPrice": "1.25", "volume": "1000", "quoteVolume": "1250",
                     "priceChangePercent": "2.5", "count": 42},
        futures_ticker={"lastPrice": "1.24", "volume": "2000", "quoteVolume": "2480"},
        oi_rows=[{"timestamp": 1700000000000, "sumOpenInterestValue": "5000"}],
        spot_available=True,
        spot_depth={"bids": [["1.24", "10"]], "asks": [["1.26", "12"]]},
        futures_depth={"bids": [["1.23", "20"]], "asks": [["1.25", "22"]]},
        fetched_at=1700000001000,
    )
    assert result["coin"]["baseAsset"] == "ABC"
    assert result["coin"]["spotAvailable"] is True
    assert result["supply"]["circulating"] is None
    assert result["supply"]["total"] is None
    assert result["supply"]["max"] is None
    assert result["supply"]["status"] == "NOT_REPORTED"
    assert "supply.circulating" in result["metadata"]["missingFields"]
    assert result["spot"]["quoteVolume"] == 1250
    assert result["futures"]["quoteVolume"] == 2480
    assert result["metadata"]["primaryProvider"] == "Binance"


def test_coin_data_center_reads_cmc_circulating_supply_when_binance_reports_it():
    result = build_coin_data(
        symbol="ABCUSDT", contract={"baseAsset": "ABC", "quoteAsset": "USDT"},
        spot_ticker={}, futures_ticker={},
        oi_rows=[{"timestamp": 1700000000000, "CMCCirculatingSupply": "123456789"}],
        spot_available=False, spot_depth={}, futures_depth={}, fetched_at=1700000001000,
    )
    assert result["supply"]["circulating"] == 123456789
    assert "CMCCirculatingSupply" in result["supply"]["source"]
    assert result["supply"]["sourceTimestamp"] == 1700000000000
    assert result["supply"]["status"] == "AVAILABLE"
